"""Frozen predictions only; run numerical work inside Slurm."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
"""Merge independently computed parts and produce an auditable README."""
from ffill_pipeline import *

def empty_2026_window(df, has_mode=True):
    """Retain the original OOS zero-window disclosures, which have no events."""
    added = []
    keys = ['sample', 'model', 'L', 'h', 'theta'] + (['mode'] if has_mode else [])
    base = df[(df['sample'] == '2026') & (df.scope == 'all') & (df.scenario == 'gross')]
    for (_, r) in base.iterrows():
        for scenario in ['gross', 'retail_zero', 'VIP9_zero']:
            mask = (df.scope == 'applicable_zero') & (df.scenario == scenario)
            for k in keys:
                mask &= df[k] == r[k]
            if mask.any():
                continue
            z = r.to_dict()
            z.update(scope='applicable_zero', scenario=scenario, n=0, n_selected=0, mean=np.nan, gross_mean=np.nan, cost_mean=np.nan, n_days=0, lo=np.nan, hi=np.nan, valid_reps=0)
            added.append(z)
    return pd.concat([df, pd.DataFrame(added)], ignore_index=True) if added else df

def main():
    tabs = RES / 'tables'
    grid = pd.concat([pd.read_csv(p, dtype={'theta': str, 'sample': str}) for p in sorted((OUT / 'parts').glob('grid_*.csv'))], ignore_index=True)
    grid = empty_2026_window(grid)
    ic = pd.concat([pd.read_csv(p, dtype={'sample': str}) for p in sorted((OUT / 'parts').glob('ic_*.csv'))], ignore_index=True)
    assert len(set(zip(grid['sample'], grid.model, grid.L))) == 8
    grid.to_csv(tabs / 'gross_net_grid.csv', index=False)
    ic.to_csv(tabs / 'ic.csv', index=False)
    keys = ['sample', 'model', 'L', 'h', 'theta', 'scenario', 'scope']
    new = grid[grid['mode'] == 'ffill']
    old = grid[grid['mode'] == 'reference']
    side = new.merge(old, on=keys, suffixes=('_ffill', '_original'), validate='one_to_one')
    for col in ['n', 'mean', 'lo', 'hi']:
        side['delta_' + col] = side[col + '_ffill'] - side[col + '_original']
    side.to_csv(tabs / 'grid_side_by_side.csv', index=False)
    ik = ['sample', 'model', 'L', 'h', 'subset', 'target']
    iside = ic[ic['mode'] == 'ffill'].merge(ic[ic['mode'] == 'reference'], on=ik, suffixes=('_ffill', '_original'), validate='one_to_one')
    iside['delta_ic'] = iside.ic_ffill - iside.ic_original
    iside.to_csv(tabs / 'ic_side_by_side.csv', index=False)
    seedparts = pd.concat([pd.read_csv(p, dtype={'theta': str, 'sample': str}) for p in sorted((OUT / 'parts').glob('old_seed_*.csv'))], ignore_index=True)
    seedparts = empty_2026_window(seedparts, has_mode=False)
    rec = seedparts.merge(old, on=keys, suffixes=('_rerun', '_reference'), validate='one_to_one')
    for col in ['n', 'mean', 'lo', 'hi']:
        rec['error_' + col] = rec[col + '_rerun'] - rec[col + '_reference']
    rec['passed'] = np.logical_and.reduce([np.isclose(rec[c + '_rerun'], rec[c + '_reference'], atol=1e-09, rtol=0, equal_nan=True) for c in ['n', 'mean', 'lo', 'hi']])
    rec.to_csv(tabs / 'exact_reconciliation_to_cached_reference.csv', index=False)
    dev = pd.read_csv(BASE / 'results/2026-12-05_net_returns_grid/tables/gross_net_grid.csv', dtype={'theta': str})
    win = pd.read_csv(BASE / 'results/2026-12-05_net_returns_grid/tables/gross_net_applicable_windows.csv', dtype={'theta': str})
    oos = pd.read_csv(BASE / 'results/2026-12-06_oos2026_run/tables/trading_drill.csv', dtype={'theta': str})
    refs = []
    for (sample, df, scope) in [('2021-2025', dev, 'all'), ('2021-2025', win, 'window'), ('2026', oos, 'all')]:
        df = df[(df.h == 5) & df.L.isin([1, 2])]
        if sample == '2026':
            df = df[df.scope == 'pooled']
            for (_, r) in df.iterrows():
                refs.append(dict(sample=sample, model=r.model, L=r.L, h=5, theta=r.theta, scenario=r.scenario, scope='all' if r.scenario in ['gross', 'retail_dated', 'VIP9_dated'] else 'applicable_zero' if r.scenario.endswith('_zero') else 'applicable_outside', n=r.n, mean=r['mean'], lo=r.mean_lo, hi=r.mean_hi))
        else:
            for (_, r) in df.iterrows():
                sc = 'all' if scope == 'all' else 'applicable_' + r['group']
                refs.append(dict(sample=sample, model=r.model, L=r.L, h=5, theta=r.theta, scenario=r.scenario, scope=sc, n=r.n, mean=r.mean_net, lo=r.mean_net_lo, hi=r.mean_net_hi))
                refs.append(dict(sample=sample, model=r.model, L=r.L, h=5, theta=r.theta, scenario='gross', scope=sc, n=r.n, mean=r.mean_g, lo=r.mean_g_lo, hi=r.mean_g_hi))
    pub = pd.DataFrame(refs).drop_duplicates(keys)
    pub = seedparts.merge(pub, on=keys, suffixes=('_rerun', '_published'), validate='one_to_one')
    for col in ['n', 'mean', 'lo', 'hi']:
        pub['error_' + col] = pub[col + '_rerun'] - pub[col + '_published']
    pub['passed'] = np.logical_and.reduce([np.isclose(pub[c + '_rerun'], pub[c + '_published'], atol=1e-09, rtol=0, equal_nan=True) for c in ['n', 'mean', 'lo', 'hi']])
    pub.to_csv(tabs / 'published_cell_reconciliation.csv', index=False)
    pos = new[(new.scenario != 'gross') & (new['mean'] > 0)]
    pos.to_csv(tabs / 'any_positive_net.csv', index=False)
    actual_positive = pos[(pos.scope != 'all') | pos.scenario.isin(['retail_dated', 'VIP9_dated'])]
    counts = pd.read_csv(tabs / 'event_counts.csv')
    pred = pd.read_csv(tabs / 'prediction_reconciliation.csv')
    target = pd.read_csv(tabs / 'target_reconciliation.csv')
    iccheck = pd.read_csv(tabs / 'published_ic_reconciliation.csv')
    bridge = pd.read_csv(BASE / 'results/2026-12-06_referee_pkg1/tables/C1_bridge.csv')
    bridge = bridge[(bridge.h == 5) & bridge.row.isin(['c', 'd'])].copy()
    bridge['L'] = bridge.row.map({'c': 1, 'd': 2})
    bridge = ic[(ic['sample'] == '2021-2025') & (ic.model == 'T23') & (ic['mode'] == 'exact') & (ic.subset == 'original_common') & (ic.target == 'simple_sum')].merge(bridge[['L', 'pooled_ic', 'n']], on='L', suffixes=('', '_published'), validate='one_to_one')
    bridge['error'] = abs(bridge.ic - bridge.pooled_ic)
    bridge['passed'] = (bridge.error <= 1e-09) & (bridge.n == bridge.n_published)
    bridge.to_csv(tabs / 'appendix_f_bridge_reconciliation.csv', index=False)
    passall = bool(rec.passed.all() and pub.passed.all() and pred.passed.all() and target.passed.all() and iccheck.passed.all() and bridge.passed.all())
    facts = []
    for sample in ['2021-2025', '2026']:
        p = pos[(pos['sample'] == sample) & (pos.n >= 1000)]
        row = side[(side['sample'] == sample) & (side.model == 'T23') & (side.L == 1) & (side.theta == 'all') & (side.scope == 'all') & (side.scenario == 'gross')].iloc[0]
        i = iside[(iside['sample'] == sample) & (iside.model == 'T23') & (iside.L == 1) & (iside.subset == 'all_events') & (iside.target == 'simple_sum')].iloc[0]
        ci = iside[(iside['sample'] == sample) & (iside.model == 'T23') & (iside.L == 1) & (iside.subset == 'original_common') & (iside.target == 'simple_sum')].iloc[0]
        facts.append(f"For {sample}, forward-filled entry prices {('leave no' if len(p) == 0 else 'produce ' + str(len(p)))} tested cost specifications with at least 1,000 events and a positive net mean (entry delays of one or two seconds, h=5, both models and all eight thresholds). For the unthresholded one-second delayed trees, the gross mean changes from {row.mean_original:.6f} to {row.mean_ffill:.6f} bp (change {row.delta_mean:+.6f} bp), and pooled IC for the two-leg simple gross return changes from {i.ic_original:.6f} to {i.ic_ffill:.6f} (change {i.delta_ic:+.6f}). On a fixed original common nonbalanced event set defined as in Appendix F, IC changes from {ci.ic_original:.6f} to {ci.ic_ffill:.6f} (change {ci.delta_ic:+.6f}).")
        if len(p):
            ap = actual_positive[(actual_positive['sample'] == sample) & (actual_positive.n >= 1000)]
            facts.append(f'Among the positive rows with at least 1,000 events, {len(ap)} use costs in their actual applicable windows or the dated schedules; the remaining {len(p) - len(ap)} are full-sample fixed-cost sensitivities, including hypothetical zero-fee costs where applicable.')
if __name__ == '__main__':
    main()
