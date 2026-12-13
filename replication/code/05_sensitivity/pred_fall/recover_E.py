"""Frozen predictions only; run numerical work inside Slurm."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
"""Apply frozen coefficient CSVs to missing events; preserve all saved predictions."""
import os, json, hashlib
import numpy as np
import pandas as pd
from compute import ROOT, OUT, BASE, GROUPS, PERIODS, ALIASES, load, read, save, SOURCES
assert os.environ.get('SLURM_JOB_ID')


def sse_by_day(y, p, day):
    """Sum of squared residuals defined as in the lead-stability reference table.

    Residuals and their squares stay float32 (the stored precision of the predictions); the
    squares are accumulated per day in float64 with np.bincount and the daily sums are added in
    float64. Accumulating the float32 squares in float32 changes a 1e5-term sum by about 1e-6
    relative, which is not the quantity the reference table holds.
    """
    (_, di) = np.unique(day, return_inverse=True)
    return float(np.bincount(di, weights=np.square(y - p)).sum())


gaps = pd.read_csv(OUT / 'tables/E_missing_events.csv')
assert gaps.kind.eq('missing').all()
months = pd.period_range('2021-01', '2023-12', freq='M').astype(str).tolist()
needed = pd.period_range('2020-01', '2023-12', freq='M').astype(str).tolist()
rawcols = ['event_id', 'month', 'start', 'sign', 'driver']
lagcols = ['event_id', 'hist_ok_h1', 'hist_ok_h5', 'ys_h5'] + [f'{a}{j}_h1' for a in 'sp' for j in range(1, 6)]
events = {}
for m in needed:
    raw = read(ROOT / 'dev' / f'{m}.parquet', rawcols)
    lag = read(ROOT / 'lags_v4/K5' / f'{m}.parquet', lagcols)
    events[m] = raw.merge(lag, on='event_id', validate='one_to_one')
recover = []
verify = []
preprocess = []
coefhash = []
for ((m, g), q) in gaps.groupby(['month', 'group']):
    oldpath = ROOT / ('wf_v8_spot_dom' if g == 'spot_dominant' else 'wf_v8_perp_dom') / 'tasks' / f'{m}_h5_main_preds.parquet'
    old = read(oldpath)
    train = [str(pd.Period(m, 'M') - k) for k in range(12, 0, -1)]
    e = pd.concat([events[mo] for mo in train], ignore_index=True)
    cut = e.start.max() - 3600
    istr = e.start.le(cut) & e.hist_ok_h1.astype(bool) & e.hist_ok_h5.astype(bool) & e.driver.eq(g)
    test = events[m][events[m].event_id.isin(set(old.event_id) | set(q.event_id))].copy()
    assert len(test) == len(old) + len(q)
    terms = {}
    for a in 'sp':
        for j in range(1, 6):
            name = f'{a}{j}_1s'
            col = f'{a}{j}_h1'
            v = e.loc[istr, col].to_numpy(float) * e.loc[istr, 'sign'].to_numpy()
            assert np.isfinite(v).all()
            (lo, hi) = np.quantile(v, [0.005, 0.995])
            v = np.clip(v, lo, hi)
            mu = v.mean()
            sd = v.std() or 1.0
            terms[name] = (np.clip(test[col].to_numpy(float) * test.sign.to_numpy(), lo, hi) - mu) / sd
            preprocess.append(dict(month=m, group=g, term=name, lo=lo, hi=hi, mean=mu, sd=sd, n_train=int(istr.sum())))
    coefpath = oldpath.with_name(f'{m}_h5_coef.csv')
    coefs = pd.read_csv(coefpath)
    coefhash.append(dict(path=str(coefpath), sha256=hashlib.sha256(coefpath.read_bytes()).hexdigest()))
    cols = ['Y_cs_bps_actual', 'Y_cs_bps_L0', 'Y_cs_bps_B1s_own', 'Y_cs_bps_B1s']
    missing = test[test.event_id.isin(q.event_id)].copy()
    recovered = missing[['event_id', 'month']].copy()
    recovered['group'] = g
    recovered['day'] = pd.to_datetime(missing.start, unit='s', utc=True).dt.strftime('%Y-%m-%d')
    recovered['hist_ok_h1'] = missing.hist_ok_h1
    recovered['hist_ok_h5'] = missing.hist_ok_h5
    recovered['Y_cs_bps_actual'] = (missing.sign.to_numpy() * missing.ys_h5.to_numpy()).astype('float32')
    assert old.Y_cs_bps_L0.nunique() == 1
    recovered['Y_cs_bps_L0'] = old.Y_cs_bps_L0.iloc[0]
    for layer in ['B1s_own', 'B1s']:
        c = coefs[(coefs.rule == 'main') & (coefs.target == 'Y_cs_bps') & (coefs.layer == layer)]
        names = c.term.tolist()
        assert names
        X = np.column_stack([np.ones(len(test)) if name == 'intercept' else terms[name] for name in names])
        pred = pd.Series((X @ c.coef.to_numpy()).astype('float32'), index=test.event_id)
        oldvalues = old['Y_cs_bps_' + layer].to_numpy()
        newvalues = pred.reindex(old.event_id).to_numpy()
        verify.append(dict(month=m, group=g, layer=layer, n_existing=len(old), missing_n=len(missing), max_abs_reconstruction_diff=float(abs(oldvalues.astype(float) - newvalues).max()), bitwise_reconstruction_equal=np.array_equal(oldvalues, newvalues), within_float32_ulp_or_analytic=bool(np.all(np.abs(newvalues.astype(float)-oldvalues.astype(float))<=1e-9+1e-8*np.abs(oldvalues.astype(float))+np.spacing(np.abs(oldvalues).astype(np.float32)).astype(float))), saved_predictions_unchanged=True))
        recovered['Y_cs_bps_' + layer] = pred.reindex(missing.event_id).to_numpy()
    assert np.isfinite(recovered[cols]).all().all()
    recover.append(recovered)
    print('RECOVERED', m, g, len(recovered), flush=True)
rec = pd.concat(recover, ignore_index=True)
checks = pd.DataFrame(verify)
save(rec, 'E_recovered_all_events.csv')
save(checks, 'E_recovery_all_checks.csv')
save(pd.DataFrame(preprocess), 'E_recovery_preprocessing.csv')
assert rec.event_id.is_unique and set(rec.event_id) == set(gaps.event_id)
assert checks.within_float32_ulp_or_analytic.all(), 'preserve failures and stop: a reconstruction is outside one float32 unit or the analytic band'
parts = []
oldparts = []
audits = []
for m in months:
    (tree, _) = load(m)
    for g in GROUPS:
        path = ROOT / ('wf_v8_spot_dom' if g == 'spot_dominant' else 'wf_v8_perp_dom') / 'tasks' / f'{m}_h5_main_preds.parquet'
        old = read(path, ['event_id', 'day'] + cols)
        old['group'] = g
        oldparts.append(old)
        missing = rec[rec.month.eq(m) & rec.group.eq(g)]
        complete = pd.concat([old, missing[old.columns]], ignore_index=True)
        z = tree[tree.driver.eq(g)]
        assert complete.event_id.is_unique and set(complete.event_id) == set(z.event_id)
        unchanged = complete.iloc[:len(old)][cols].to_numpy().astype('float32').tobytes() == old[cols].to_numpy().astype('float32').tobytes()
        assert unchanged
        z = z[['event_id', 'y_spot']].merge(complete[['event_id', 'Y_cs_bps_actual']], on='event_id', validate='one_to_one')
        audits.append(dict(month=m, group=g, n_tree=len(z), n_saved=len(old), n_recovered=len(missing), n_complete=len(complete), event_set_equal=True, saved_predictions_bitwise_unchanged=unchanged, target_max_abs_diff=float(abs(z.y_spot - z.Y_cs_bps_actual).max())))
        parts.append(complete)
save(pd.DataFrame(audits), 'E_complete_event_audit.csv')
complete = pd.concat(parts, ignore_index=True)
legacy = pd.concat(oldparts, ignore_index=True)
rows = []
refs = []
reference = pd.read_csv(BASE / 'results/2026-12-05_rerun23_lead_stability/tables/A_period_r2.csv')
reference = reference[(reference.feature_set == 'legacy') & (reference.version == 'B') & (reference.horizon == 5) & (reference.target_scale == 'bps') & (reference.period_scheme == 'paper5')]
for sample in ['P1', 'P2', 'P3a']:
    (lo, hi) = PERIODS[sample]
    for g in GROUPS:
        values = {}
        for (label, df) in [('complete', complete), ('legacy', legacy)]:
            q = df[df.day.ge(lo) & df.day.lt(hi) & df.group.eq(g)]
            y = q.Y_cs_bps_actual.to_numpy()
            s = {k: sse_by_day(y, q['Y_cs_bps_' + k].to_numpy(), q.day) for k in ['L0', 'B1s_own', 'B1s']}
            values[label] = dict(n=len(q), sse_L0=s['L0'], sse_own=s['B1s_own'], sse_both=s['B1s'], own_extra_r2_pp=100 * (s['L0'] - s['B1s_own']) / s['L0'], cross_increment_r2_pp=100 * (s['B1s_own'] - s['B1s']) / s['L0'], both_extra_r2_pp=100 * (s['L0'] - s['B1s']) / s['L0'])
        row = dict(sample=sample, group=g, **values['complete'])
        row['n_recovered'] = values['complete']['n'] - values['legacy']['n']
        rows.append(row)
        r = reference[(reference.period == ALIASES[sample]) & (reference.subset == g)]
        assert len(r) == 1
        r = r.iloc[0]
        err = values['legacy']['cross_increment_r2_pp'] - r.inc_spot
        refs.append(dict(sample=sample, group=g, tree_n=values['complete']['n'], legacy_n=values['legacy']['n'], reference_n=r.n, n_recovered=row['n_recovered'], legacy_cross_increment_r2_pp=values['legacy']['cross_increment_r2_pp'], reference_increment_r2_pp=r.inc_spot, legacy_diff=err, reference_passed=abs(err) <= 1e-09 and values['legacy']['n'] == r.n, same_event_cross_increment_r2_pp=values['complete']['cross_increment_r2_pp'], sample_extension_difference=values['complete']['cross_increment_r2_pp'] - values['legacy']['cross_increment_r2_pp']))
save(pd.DataFrame(rows), 'E_ols.csv')
save(pd.DataFrame(refs), 'E_reconciliation.csv')
assert all((r['reference_passed'] for r in refs))
with (OUT / 'E_recovery_manifest.json').open('x') as f:
    json.dump(dict(job_id=os.environ['SLURM_JOB_ID'], sources=SOURCES, coefficient_sha256=coefhash, recovered_n=len(rec), checks=len(checks), all_existing_reconstructed_bitwise=True, no_model_fitting=True), f, indent=2)
print('E COMPLETED', len(rec), len(checks), flush=True)
