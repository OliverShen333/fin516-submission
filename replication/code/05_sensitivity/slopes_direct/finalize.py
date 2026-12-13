"""Frozen predictions only; run numerical work inside Slurm."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
"""Merge the direct test, exact baseline checks, funding copy, and coefficient audit."""
from run import *
import analytic as _parity

def main():
    c.assert_job()
    quota()
    import hashlib, platform, scipy, sklearn, pyarrow
    sources = ['code/final23_models/common.py', 'code/final23_models/signal_wf_v9_original.py', 'code/final23_models/evaluate.py', 'code/referee_pkg1/common_ref.py', 'code/referee_pkg1/evaluate_a.py', 'code/ols_groups/run.py', 'code/slopes_direct/run.py', 'code/slopes_direct/finalize.py']
    (RES / 'checks/provenance.json').write_text(json.dumps(dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__, pyarrow=pyarrow.__version__, sha256={p: hashlib.sha256((BASE / p).read_bytes()).hexdigest() for p in sources}), indent=2))
    baseline = pd.read_csv(BASE / 'results/2026-12-06_referee_pkg1/tables/A_baselines.csv', float_precision='round_trip')
    new = pd.concat([pd.read_csv(RES / 'parts' / f'new_{k}.csv') for k in range(8)], ignore_index=True)
    new.loc[new['sample'].eq('2026'), 'upstream_period'] = 'OOS2026'
    new['driver_label'] = new.driver.map({'spot_dominant': 'spot_led', 'perp_dominant': 'perp_led', 'combined': 'combined'})
    keys = ['model', 'scale', 'role', 'period', 'driver']
    metrics = [m + s for m in ['ic', 'rank_ic', 'r2_centered'] for s in ['', '_lo', '_hi']]
    rawnew = pd.concat([pd.read_csv(RES / 'parts' / f'new_{k}.csv', float_precision='round_trip') for k in range(8)], ignore_index=True)
    rawold = pd.concat([pd.read_csv(OLD.parent / 'parts' / f'A_{k}.csv', float_precision='round_trip') for k in range(8)], ignore_index=True)
    rawnew = rawnew[rawnew['sample'].eq('2021-2025') & rawnew.model.isin(['dev_ret', 'ret_only'])]
    raw = rawnew.merge(rawold, on=keys, suffixes=('_new', '_old'), validate='one_to_one')
    rawchecks = [{**{k: r[k] for k in keys}, 'metric': col, 'max_error': abs(r[col + '_new'] - r[col + '_old']), 'passed': bool(_parity.close(r[col + '_old'], r[col + '_new'], column=col))} for (_, r) in raw.iterrows() for col in metrics + ['n', 'days']]
    pd.DataFrame(rawchecks).to_csv(RES / 'checks/A_baselines_raw_metric_reconciliation.csv', index=False)
    assert all((r['passed'] for r in rawchecks)), 'Raw metric calculation is outside the analytic band'
    recomputed = new[(new['sample'] == '2021-2025') & new.model.isin(['dev_ret', 'ret_only'])]
    reconciled = recomputed.merge(baseline, on=keys, suffixes=('_new', '_old'), validate='one_to_one')
    checks = []
    for (_, r) in reconciled.iterrows():
        for col in metrics + ['n', 'days']:
            err = abs(r[col + '_new'] - r[col + '_old'])
            checks.append({**{k: r[k] for k in keys}, 'metric': col, 'max_error': err, 'passed': bool(_parity.close(r[col + '_old'], r[col + '_new'], column=col))})
    pd.DataFrame(checks).to_csv(RES / 'checks/A_baselines_metric_reconciliation.csv', index=False)
    assert len(recomputed) == len(reconciled) == 144
    assert all((r['passed'] for r in checks)), 'Metric reconciliation is outside the analytic band'
    fitchecks = []
    fits = []
    for tm in MONTHS:
        obj = json.loads((RES / 'checks' / f'fit_{tm}.json').read_text())
        fits.append(obj)
        fitchecks.extend(obj['checks'])
    pd.DataFrame(fitchecks).to_csv(RES / 'checks/A_baselines_prediction_reconciliation.csv', index=False)
    assert len(fitchecks) == 480 and all((r['passed'] for r in fitchecks))
    controls = baseline[baseline.model.isin(['dev_only', 'ret_only', 'dev_ret', 'O23', 'ols_inter']) & baseline.role.isin(['following', 'leading'])].copy()
    controls['sample'] = '2021-2025'
    controls['source'] = 'A_baselines.csv (copied)'
    fresh = new[new.model.isin(SPECS)].copy()
    fresh['source'] = 'slopes_direct OLS'
    hist = pd.concat([controls, fresh[fresh['sample'] == '2021-2025']], ignore_index=True)
    hist.to_csv(RES / 'tables/A_baselines.csv', index=False)
    fresh.to_csv(RES / 'tables/A_new_models.csv', index=False)
    oos = new[new['sample'] == '2026'].copy()
    oos.to_csv(RES / 'tables/A_oos2026.csv', index=False)
    funding = pd.read_csv(BASE / 'results/2026-12-07_ols_groups/tables/C_ols_only_models.csv', float_precision='round_trip')
    funding = funding[funding.model.eq('funding_only') & funding.subset.isin(['combined', 'spot_dominant']) & funding.target.isin(['following', 'leading'])].copy()
    funding.to_csv(RES / 'tables/funding_only.csv', index=False)
    summary = []
    for (sample, table) in [('2021-2025', hist), ('2026', oos)]:
        for model in table.model.unique():
            row = dict(sample=sample, model=model)
            for (col, role, scale, driver) in [('follower_bp', 'following', 'bps', 'combined'), ('follower_norm', 'following', 'norm', 'combined'), ('follower_norm_spot_led', 'following', 'norm', 'spot_dominant'), ('leader_bp', 'leading', 'bps', 'combined'), ('leader_norm', 'leading', 'norm', 'combined')]:
                z = table[table.model.eq(model) & table.period.isin(['ALL', 'OOS2026']) & table.role.eq(role) & table.scale.eq(scale) & table.driver.eq(driver)]
                assert len(z) == 1, (sample, model, col, len(z))
                for suf in ['', '_lo', '_hi']:
                    row[col + suf] = z.iloc[0]['ic' + suf]
            summary.append(row)
    for sample in funding['sample'].unique():
        row = dict(sample=sample, model='funding_only')
        for (col, role, scale, driver) in [('follower_bp', 'following', 'bps', 'combined'), ('follower_norm', 'following', 'norm', 'combined'), ('follower_norm_spot_led', 'following', 'norm', 'spot_dominant'), ('leader_bp', 'leading', 'bps', 'combined'), ('leader_norm', 'leading', 'norm', 'combined')]:
            z = funding[funding['sample'].eq(sample) & funding.target.eq(role) & funding.scale.eq(scale) & funding.subset.eq(driver)]
            assert len(z) == 1
            for suf in ['', '_lo', '_hi']:
                row[col + suf] = z.iloc[0]['ic' + suf]
        summary.append(row)
    pd.DataFrame(summary).to_csv(RES / 'tables/table3_rows.csv', index=False)
    monthly = []
    for tm in MONTHS:
        d = predictions([tm])
        d = d[d.driver.eq('spot_dominant')]
        y = ev.array(d, 'following', 'norm')
        for model in ['dev_ret', 'dev_ret_inter', 'ret_only']:
            x = ev.array(d, 'following', 'norm', model)
            monthly.append(dict(sample='2021-2025' if tm < '2026' else '2026', month=tm, model=model, scale='norm', role='following', driver='spot_dominant', horizon=5, n=len(d), days=d.day.nunique(), ic=c.vals(c.daily12(d, y, x).sum(0))[0]))
    pd.DataFrame(monthly).to_csv(RES / 'tables/monthly_IC.csv', index=False)
    coef = pd.concat([pd.read_csv(RES / 'checks' / f'coef_{tm}.csv', float_precision='round_trip') for tm in MONTHS], ignore_index=True)
    coef.to_csv(RES / 'tables/deviation_coefficients_monthly.csv', index=False)
    signs = []
    counts = []
    for basis in ['leg', 'role']:
        keys = ['sample', 'month', 'scale', 'model', 'feature', basis]
        p = coef.pivot(index=keys, columns='driver', values='beta_effective').reset_index()
        p['opposite_sign'] = p.spot_dominant * p.perp_dominant < 0
        p['basis'] = basis
        p = p.rename(columns={basis: 'target'})
        signs.append(p)
        g = p.groupby(['sample', 'scale', 'model', 'feature', 'basis', 'target']).opposite_sign.agg(['sum', 'count']).reset_index().rename(columns={'sum': 'months_opposite', 'count': 'months_total'})
        counts.append(g)
    pd.concat(signs).to_csv(RES / 'tables/deviation_signs_monthly.csv', index=False)
    pd.concat(counts).to_csv(RES / 'tables/deviation_sign_summary.csv', index=False)
    histkey = ['model', 'scale', 'role', 'period', 'driver']
    assert len(hist) == 576 and (not hist.duplicated(histkey).any())
    copied = pd.read_csv(RES / 'tables/A_baselines.csv', float_precision='round_trip')
    copied = copied[copied.model.isin(controls.model.unique())].merge(controls, on=histkey, suffixes=('_copy', '_source'), validate='one_to_one')
    copychecks = [dict(table='A_baselines', column=col, passed=bool((copied[col + '_copy'] == copied[col + '_source']).all())) for col in metrics + ['n', 'days']]
    ff = pd.read_csv(RES / 'tables/funding_only.csv', float_precision='round_trip')
    for col in funding:
        copychecks.append(dict(table='funding_only', column=col, passed=bool(ff[col].equals(funding[col].reset_index(drop=True)))))
    pd.DataFrame(copychecks).to_csv(RES / 'checks/copied_rows_reconciliation.csv', index=False)
    assert all((row['passed'] for row in copychecks))
    (RES / 'checks/delivery.json').write_text(json.dumps(dict(prediction_checks=len(fitchecks), metric_checks=len(checks), all_zero=True, historical_rows=len(hist), new_rows=len(fresh), oos_rows=len(oos), funding_rows=len(funding), monthly_rows=len(monthly), models=list(SPECS), seconds_fit_total=sum((x['seconds'] for x in fits)), peak_fit_memory_mb=max((x['maxrss_mb'] for x in fits))), indent=2))
    print(pd.DataFrame(summary).to_string(index=False), flush=True)
if __name__ == '__main__':
    main()
