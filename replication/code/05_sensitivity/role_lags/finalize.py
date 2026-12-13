"""Frozen predictions only; run numerical work inside Slurm."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import analytic as _parity
"""Export role rows, exact baseline audits, and explicit equivalence diagnostics."""
from run import *
import hashlib, platform

def main():
    c.assert_job()
    quota()
    keys = ['model', 'scale', 'role', 'period', 'driver']
    metrics = [m + suf for m in ['ic', 'rank_ic', 'r2_centered'] for suf in ['', '_lo', '_hi']]
    new = pd.concat([pd.read_csv(RES / 'parts' / f'new_{k}.csv') for k in range(8)], ignore_index=True)
    old = pd.read_csv(BASE / 'results/2026-12-06_referee_pkg1/tables/A_baselines.csv', float_precision='round_trip')
    aud = new[new.model.eq('ret_only') & new['sample'].eq('2021-2025')].merge(old, on=keys, suffixes=('_new', '_old'), validate='one_to_one')
    assert len(aud) == 72
    checks = [{**{k: r[k] for k in keys}, 'metric': col, 'max_error': abs(r[col + '_new'] - r[col + '_old']), 'passed': bool(_parity.close(r[col + '_old'], r[col + '_new'], column=col))} for (_, r) in aud.iterrows() for col in metrics + ['n', 'days']]
    pd.DataFrame(checks).to_csv(RES / 'checks/A_baselines_metric_reconciliation.csv', index=False)
    assert all((r['passed'] for r in checks))
    oosold = pd.read_csv(BASE / 'results/2026-12-08_slopes_direct/tables/A_oos2026.csv', float_precision='round_trip')
    oo = new[new.model.eq('ret_only') & new['sample'].eq('2026')].merge(oosold, on=keys, suffixes=('_new', '_old'), validate='one_to_one')
    assert len(oo) == 12
    oochecks = [{**{k: r[k] for k in keys}, 'metric': col, 'max_error': abs(r[col + '_new'] - r[col + '_old']), 'passed': bool(_parity.close(r[col + '_old'], r[col + '_new'], column=col))} for (_, r) in oo.iterrows() for col in metrics + ['n', 'days']]
    pd.DataFrame(oochecks).to_csv(RES / 'checks/OOS2026_metric_reconciliation.csv', index=False)
    assert all((r['passed'] for r in oochecks))
    fits = [json.loads((RES / 'checks' / f'fit_{tm}.json').read_text()) for tm in MONTHS]
    fc = [r for obj in fits for r in obj['checks']]
    assert len(fc) == 568 and all((r['passed'] for r in fc))
    pd.DataFrame(fc).to_csv(RES / 'checks/A_baselines_event_and_prediction_reconciliation.csv', index=False)
    pd.DataFrame([{k: v for (k, v) in obj.items() if k not in ['checks', 'design_names', 'training_months', 'train_counts']} for obj in fits]).to_csv(RES / 'checks/training_samples.csv', index=False)
    eq = pd.concat([pd.read_csv(RES / 'checks' / f'equivalence_{tm}.csv', float_precision='round_trip') for tm in MONTHS], ignore_index=True)
    eq.to_csv(RES / 'checks/role10_market_prediction_comparison.csv', index=False)
    assert eq.fixed_permutation_max_abs.max() < 1e-09
    new.to_csv(RES / 'tables/A_role_lags.csv', index=False)
    new[new['sample'].eq('2026')].to_csv(RES / 'tables/A_oos2026.csv', index=False)
    compare = new[new.model.isin(['ret_only_roles', 'role10_only'])].copy()
    compare.to_csv(RES / 'checks/IC_paired_comparisons.csv', index=False)
    market = pd.read_csv(BASE / 'results/2026-12-07_ols_groups/tables/C_ols_only_models.csv', float_precision='round_trip')
    market = market[market.model.isin(['spot_lags_only', 'perp_lags_only']) & market.target.isin(['following', 'leading']) & market.subset.isin(['combined', 'spot_dominant', 'perp_dominant'])].copy()
    market.to_csv(RES / 'tables/existing_market_lags.csv', index=False)
    summary = []
    cols = [('follower_bp', 'following', 'bps', 'combined'), ('follower_norm', 'following', 'norm', 'combined'), ('follower_norm_spot_led', 'following', 'norm', 'spot_dominant'), ('leader_bp', 'leading', 'bps', 'combined'), ('leader_norm', 'leading', 'norm', 'combined')]
    for sample in ['2021-2025', '2026']:
        for model in MODELS + ['spot_lags_only', 'perp_lags_only']:
            row = dict(sample=sample, model=model, source='role_lags' if model in MODELS else 'C_ols_only_models.csv (copied)')
            for (col, role, scale, driver) in cols:
                if model in MODELS:
                    z = new[new['sample'].eq(sample) & new.model.eq(model) & new.period.isin(['ALL', 'OOS2026']) & new.role.eq(role) & new.scale.eq(scale) & new.driver.eq(driver)]
                else:
                    z = market[market['sample'].eq(sample) & market.model.eq(model) & market.target.eq(role) & market.scale.eq(scale) & market.subset.eq(driver)]
                assert len(z) == 1, (sample, model, col)
                for suf in ['', '_lo', '_hi']:
                    row[col + suf] = z.iloc[0]['ic' + suf]
            summary.append(row)
    pd.DataFrame(summary).to_csv(RES / 'tables/table3_rows.csv', index=False)
    sources = ['code/role_lags/run.py', 'code/role_lags/finalize.py', 'code/slopes_direct/run.py', 'code/referee_pkg1/evaluate_a.py', 'code/referee_pkg1/common_ref.py', 'code/final23_models/common.py', 'code/final23_models/signal_wf_v9_original.py']
    import scipy, sklearn, pyarrow
    (RES / 'checks/provenance.json').write_text(json.dumps(dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__, pyarrow=pyarrow.__version__, sha256={p: hashlib.sha256((BASE / p).read_bytes()).hexdigest() for p in sources}), indent=2))
    (RES / 'checks/delivery.json').write_text(json.dumps(dict(metric_rows=len(new), metric_checks=len(checks), oos_metric_checks=len(oochecks), event_prediction_checks=len(fc), all_baseline_checks_zero=True, fit_seconds_total=sum((x['seconds'] for x in fits)), peak_fit_memory_mb=max((x['maxrss_mb'] for x in fits)), role_market_prediction_max_abs=float(eq.role10_vs_market_max_abs.max()), fixed_permutation_prediction_max_abs=float(eq.fixed_permutation_max_abs.max())), indent=2))
    print(pd.DataFrame(summary).to_string(index=False), flush=True)
if __name__ == '__main__':
    main()
