"""Frozen predictions only; run numerical work inside Slurm."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
"""Slurm-only aggregation, frozen-reference reconciliation and factual README."""
from pathlib import Path
import os, sys, json, hashlib, resource
import numpy as np
import pandas as pd
BASE = Path(_fin_config.resolve('repo'))
OUT = BASE / 'results/2026-12-06_ratio_robust'
T = OUT / 'tables'
WORK = Path(_fin_config.resolve('data', 'ratio_robust_20261206'))
ROOT = Path(_fin_config.resolve('data', 'derived/signal_dataset_v1'))
sys.path.insert(0, str(_fin_config.PACKAGE_DIR / 'code/05_sensitivity/sensitivity'))
import compute as legacy
assert os.environ.get('SLURM_JOB_ID')
legacy.initialize()
PERIODS = ['P1', 'P2', 'P3a', 'P3b', 'P3c', '2026']
inputs = []

def read(p):
    p = Path(p)
    inputs.append(p)
    return pd.read_csv(p, float_precision='round_trip', dtype={'period': str})

def put(d, name):
    p = T / (name + '.csv')
    content = pd.DataFrame(d).to_csv(index=False)
    if p.exists():
        assert p.read_text() == content, f'Existing result differs: {p}'
        return
    p.write_text(content)

def merge(suffix, name):
    d = pd.concat([read(WORK / 'parts' / f'{p}_{suffix}.csv') for p in PERIODS], ignore_index=True)
    put(d, name)
    return d
r = merge('ratio', 'ratio_robust')
q = merge('quantiles', 'r_quantiles')
quart = merge('quartile', 'ratio_by_D_quartile')
ext = merge('extremes', 'extreme_events')
assert len(r) == 24 and len(q) == 24 and (len(quart) == 96) and (len(ext) == 48)
assert r.n.gt(0).all() and r.D_nonpositive.sum() == r.r_missing.sum() == r.r_infinite.sum() == 0
checks = []

def check(source, period, driver, role, column, new, old):
    err = abs(float(new) - float(old))
    checks.append(dict(source=source, period=period, driver=driver, role=role, column=column, new=new, reference=old, abs_error=err, bit_exact=bool(float(new) == float(old)), tolerance=1e-09, passed=bool(err <= 1e-09)))
sens = BASE / 'results/2026-12-06_sensitivity/tables/label_catchup.csv'
ref = read(sens)
ref = ref[ref.threshold.eq('main')]
for row in r.itertuples():
    old = ref[ref.period.eq(row.period) & ref.driver.eq(row.driver)].iloc[0]
    for (col, our) in [('n', row.n), ('sum_D', row.sum_D)]:
        check(str(sens), row.period, row.driver, row.role, col, our, old[col])
    if row.role == 'F':
        for (col, our) in [('sum_F', row.sum_leg), ('F_ratio', row.sum_ratio), ('F_ratio_lo', row.sum_ratio_lo), ('F_ratio_hi', row.sum_ratio_hi)]:
            check(str(sens), row.period, row.driver, row.role, col, our, old[col])
orig = BASE / 'results/2026-12-03_convergence_monthly/tables/period.csv'
oldhist = read(orig)
oldhist = oldhist[(oldhist.horizon == 5) & (oldhist.D_bin == 'all')]
p1path = BASE / 'results/2026-12-06_sensitivity/tables/label_leader_P1.csv'
oldp1 = read(p1path)
oospath = BASE / 'results/2026-12-06_oos2026_desc/tables/comparison_catchup.csv'
oldoos = read(oospath)
oldoos = oldoos[(oldoos.period == '2026') & (oldoos.horizon == 5) & (oldoos.D_bin == 'all')]
canon = {'P2': 'P1', 'P3a': 'P2a', 'P3b': 'P2b', 'P3c': 'P2c'}
for row in r.itertuples():
    if row.period == '2026':
        old = oldoos[oldoos.driver.eq(row.driver)].iloc[0]
        source = oospath
    elif row.period == 'P1':
        if row.role == 'F':
            continue
        old = oldp1[(oldp1.period == 'P1') & oldp1.driver.eq(row.driver)].iloc[0]
        source = p1path
    else:
        old = oldhist[oldhist.period.eq(canon[row.period]) & oldhist.driver.eq(row.driver)].iloc[0]
        source = orig
    columns = [('n', row.n), ('sum_D', row.sum_D), ('sum_' + row.role, row.sum_leg), (row.role + '_ratio', row.sum_ratio), (row.role + '_ratio_lo', row.sum_ratio_lo), (row.role + '_ratio_hi', row.sum_ratio_hi)]
    for (col, value) in columns:
        check(str(source), row.period, row.driver, row.role, col, value, old[col])
for driver in ['perp_dominant', 'spot_dominant']:
    z = r[(r.driver == driver) & (r.role == 'F') & r.period.isin(['P3a', 'P3b', 'P3c'])]
    old = ref[(ref.period == 'P3') & (ref.driver == driver)].iloc[0]
    for (col, our) in [('n', z.n.sum()), ('sum_D', z.sum_D.sum()), ('sum_F', z.sum_leg.sum()), ('F_ratio', z.sum_leg.sum() / z.sum_D.sum())]:
        check(str(sens), 'P3_merged', driver, 'F', col, our, old[col])
cache = ROOT / 'wf_v32_sensitivity/events.parquet'
inputs.append(cache)
e = pd.read_parquet(cache)
assert e.event_id.is_unique and np.isfinite(e.D).all() and e.D.gt(0).all()
assert (legacy.labels(e.q.to_numpy(), 'main') == e.driver).all()
e['F5'] = np.where(e.driver.eq('spot_dominant'), e.CP, e.CS)
e['L5'] = np.where(e.driver.eq('spot_dominant'), e.CS, e.CP)
for driver in ['perp_dominant', 'spot_dominant']:
    z = e[e.day.ge('2023-03-22') & e.day.lt('2026-01-01') & e.driver.eq(driver)]
    result = legacy.cv['summarize'](legacy.cv['daily'](z, 5), 5, 7, {})
    old = ref[(ref.period == 'P3') & (ref.driver == driver)].iloc[0]
    for col in ['n', 'sum_D', 'sum_F', 'F_ratio', 'F_ratio_lo', 'F_ratio_hi']:
        check(str(sens), 'P3_direct', driver, 'F', col, result[col], old[col])
windows = {'P1': ('2021-01-01', '2022-07-08'), 'P2': ('2022-07-08', '2023-03-22'), 'P3a': ('2023-03-22', '2024-01-01'), 'P3b': ('2024-01-01', '2025-01-01'), 'P3c': ('2025-01-01', '2026-01-01'), '2026': ('2026-01-01', '2026-12-01')}
from scipy.stats import trim_mean
for row in r.itertuples():
    (a, b) = windows[row.period]
    z = e[e.day.ge(a) & e.day.lt(b) & e.driver.eq(row.driver)]
    ratio = z[row.role + '5'].to_numpy() / z.D.to_numpy()
    for (col, new, old) in [('event_sum_D', z.D.sum(), row.sum_D), ('event_sum_leg', z[row.role + '5'].sum(), row.sum_leg), ('mean', ratio.mean(), row.mean), ('median', np.median(ratio), row.median), ('trimmed_mean', trim_mean(ratio, 0.01), row.trimmed_mean)]:
        check('independent raw event arithmetic', row.period, row.driver, row.role, col, new, old)
for month in ['2021-01', '2026-01']:
    ep = ROOT / ('dev' if month < '2025' else 'lockbox_2026') / (month + '.parquet')
    lp = ROOT / ('lags_v4/K5' if month < '2026' else 'wf_v30_oos2026/lags/K5') / (month + '.parquet')
    inputs.extend([ep, lp])
    raw = pd.read_parquet(ep, columns=['event_id', 'day', 'D', 'q', 'sign', 'driver', 'spot_push_bps', 'perp_push_bps'])
    lag = pd.read_parquet(lp, columns=['event_id', 'hist_ok_h1', 'ys_h5', 'yp_h5'])
    raw = raw.merge(lag, on='event_id', validate='one_to_one', how='left', indicator=True)
    assert raw._merge.eq('both').all()
    raw = raw[raw.hist_ok_h1].copy()
    raw['CS'] = raw.sign * raw.ys_h5
    raw['CP'] = -raw.sign * raw.yp_h5
    sp = raw.spot_push_bps.clip(lower=0)
    pp = raw.perp_push_bps.clip(lower=0)
    raw['q'] = sp / (sp + pp)
    both = raw.merge(e[e.month.eq(month)], on='event_id', validate='one_to_one', suffixes=('_raw', '_cache'), indicator='_cache_merge')
    assert len(both) == len(raw) == int(e.month.eq(month).sum()) and both._cache_merge.eq('both').all()
    for col in ['D', 'q', 'CS', 'CP']:
        check('original monthly event+lag vs frozen cache', month, 'all', 'both', col, np.max(abs(both[col + '_raw'] - both[col + '_cache'])), 0)
    assert both.driver_raw.eq(both.driver_cache).all()
put(checks, 'reconciliation')
assert all((x['passed'] for x in checks)), [x for x in checks if not x['passed']]
ordering = []
for role in ['F', 'L']:
    for driver in ['perp_dominant', 'spot_dominant']:
        z = r[(r.role == role) & (r.driver == driver)].set_index('period').loc[PERIODS]
        for metric in ['sum_ratio', 'mean', 'median', 'trimmed_mean']:
            ordering.append(dict(comparison='period_order', role=role, driver=driver, period='all', metric=metric, order=' < '.join(z.sort_values(metric).index), same_as_sum_ratio=bool(np.array_equal(np.argsort(z[metric]), np.argsort(z.sum_ratio)))))
    for period in PERIODS:
        z = r[(r.role == role) & (r.period == period)].set_index('driver')
        baseline = np.sign(z.loc['perp_dominant', 'sum_ratio'] - z.loc['spot_dominant', 'sum_ratio'])
        for metric in ['sum_ratio', 'mean', 'median', 'trimmed_mean']:
            sign = np.sign(z.loc['perp_dominant', metric] - z.loc['spot_dominant', metric])
            ordering.append(dict(comparison='driver_order', role=role, driver='both', period=period, metric=metric, order='perp > spot' if sign > 0 else 'perp < spot' if sign < 0 else 'equal', same_as_sum_ratio=bool(sign == baseline)))
put(ordering, 'ordering')
