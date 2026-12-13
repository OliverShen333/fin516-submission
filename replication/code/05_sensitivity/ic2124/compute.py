"""Frozen predictions only; run numerical work inside Slurm."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
"""Read frozen h5 forecasts only; run pilot/full through run.sbatch."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import time

import numpy as np
import pandas as pd

BASE = Path(_fin_config.resolve('repo'))
OUT = BASE / 'results/2026-12-06_ic2124'
SOURCE = Path(_fin_config.resolve('data','derived/signal_dataset_v1/wf_v21_final23/tasks'))
REF = BASE / 'results/2026-12-05_final23_models/tables'
MODELS = ['O23', 'T23', 'N23']
ROLES = ['following', 'leading']
SCALES = ['bps', 'norm']


def save(df, name):
    with (OUT / 'tables' / name).open('x') as f:
        df.to_csv(f, index=False, float_format='%.17g')


def fingerprint(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return dict(path=str(path), bytes=path.stat().st_size, sha256=h.hexdigest())


def read_month(month, manifest):
    tp = SOURCE / f'{month}_h5_trees.parquet'
    npth = SOURCE / f'{month}_h5_mlp.parquet'
    targets = [f'Y_{leg}_{scale}' for leg in ['cs', 'cp'] for scale in SCALES]
    cols = ['event_id', 'month', 'day', 'driver']
    cols += [t + '_actual' for t in targets]
    cols += [t + '__frozen__' + m for t in targets for m in ['O23', 'T23']]
    d = pd.read_parquet(tp, columns=cols)
    neural = pd.read_parquet(npth, columns=['event_id'] + [t + '__mlp' for t in targets])
    assert d.event_id.is_unique and neural.event_id.is_unique
    assert d.event_id.tolist() == neural.event_id.tolist(), month
    assert (d.month == month).all()
    assert d.day.astype(str).str.startswith(month).all()
    for t in targets:
        d[t + '__frozen__N23'] = neural[t + '__mlp'].to_numpy()
    manifest.extend([fingerprint(tp), fingerprint(npth)])
    selected = d.driver.isin(['spot_dominant', 'perp_dominant'])
    audit = dict(month=month, raw_n=len(d), excluded_n=int((~selected).sum()), n=int(selected.sum()))
    d = d.loc[selected].reset_index(drop=True)
    assert np.isfinite(d.drop(columns=['event_id', 'month', 'day', 'driver']).to_numpy()).all()
    print('MONTH', audit, flush=True)
    return d, audit


def summarize(d, sample):
    rows = []
    for model in MODELS:
        for role in ROLES:
            cs = (d.driver.to_numpy() == 'spot_dominant')
            if role == 'following':
                cs = ~cs
            for scale in SCALES:
                a, b = f'Y_cs_{scale}', f'Y_cp_{scale}'
                y = np.where(cs, d[a + '_actual'], d[b + '_actual']).astype(float)
                suffix = '__frozen__' + model
                x = np.where(cs, d[a + suffix], d[b + suffix]).astype(float)
                # Direct event-level Pearson: center merged arrays, never average ICs.
                ic = float(np.corrcoef(x, y)[0, 1])
                assert np.isfinite(ic) and -1 <= ic <= 1
                rows.append(dict(sample=sample, model=model, role=role, scale=scale, n=len(y), ic=ic))
    return pd.DataFrame(rows)


def reconcile(result, pilot):
    ref = pd.read_csv(REF / ('monthly_metrics.csv' if pilot else 'period_metrics.csv'))
    ref = ref[(ref.horizon == 5) & (ref.driver == 'combined') & ref.model.isin(MODELS)]
    ref = ref[ref.month == ('2021-01' if pilot else 'ALL')].copy()
    if pilot:
        ref['sample'] = '2021-01'
    else:
        ref = ref[ref.period.isin(['P2c', 'ALL'])].copy()
        ref['sample'] = ref.period.map({'P2c': '2025', 'ALL': '2021-2025'})
    keys = ['sample', 'model', 'role', 'scale']
    r = result.merge(ref[keys + ['n', 'ic']], on=keys, suffixes=('_recomputed', '_existing'), validate='one_to_one')
    assert len(r) == (12 if pilot else 24)
    r['n_diff'] = r.n_recomputed - r.n_existing
    r['ic_diff'] = r.ic_recomputed - r.ic_existing
    r['abs_ic_diff'] = r.ic_diff.abs()
    r['passed'] = (r.n_diff == 0) & (r.abs_ic_diff <= 1e-9)
    return r


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['pilot', 'full'])
    args = parser.parse_args()
    t0 = time.perf_counter()
    pilot = args.mode == 'pilot'
    if not pilot:
        prior = pd.read_csv(OUT / 'tables/pilot_reconciliation.csv')
        assert len(prior) == 12 and prior.passed.all(), 'pilot must pass before full run'
    months = ['2021-01'] if pilot else pd.period_range('2021-01', '2025-12', freq='M').astype(str).tolist()
    parts, audit, manifest = [], [], []
    for month in months:
        d, a = read_month(month, manifest)
        parts.append(d)
        audit.append(a)
    d = pd.concat(parts, ignore_index=True)
    assert d.event_id.is_unique
    if pilot:
        result = summarize(d, '2021-01')
    else:
        windows = {'2021-2024': ('2021-01-01', '2025-01-01'),
                   '2025': ('2025-01-01', '2026-01-01'),
                   '2021-2025': ('2021-01-01', '2026-01-01')}
        windows.update({str(y): (f'{y}-01-01', f'{y+1}-01-01') for y in range(2021, 2025)})
        day = d.day.astype(str)
        result = pd.concat([summarize(d[(day >= a) & (day < b)], sample)
                            for sample, (a, b) in windows.items()], ignore_index=True)
        counts = result.pivot(index=['model', 'role', 'scale'], columns='sample', values='n')
        assert (counts['2021-2025'] == counts['2021-2024'] + counts['2025']).all()
        assert (counts['2021-2024'] == counts[['2021', '2022', '2023', '2024']].sum(axis=1)).all()
        assert result.groupby('sample').n.nunique().eq(1).all()
        # Read-only 2026 reference snapshot; no 2026 event forecasts are read/recomputed.
        oo = pd.read_csv(BASE / 'results/2026-12-06_oos2026_run/tables/pooled_metrics.csv')
        oo = oo[(oo.protocol == 'A') & (oo.month == 'ALL') & (oo.horizon == 5)
                & (oo.driver == 'combined') & oo.model.isin(MODELS)]
        assert len(oo) == 12
        save(oo[['protocol', 'month', 'horizon', 'driver', 'model', 'role', 'scale', 'n', 'ic']], 'reference_2026.csv')
    rec = reconcile(result, pilot)
    save(result, 'pilot_ic.csv' if pilot else 'ic_2124.csv')
    save(rec, 'pilot_reconciliation.csv' if pilot else 'reconciliation.csv')
    save(pd.DataFrame(audit), 'pilot_event_counts.csv' if pilot else 'event_counts.csv')
    report = dict(mode=args.mode, job_id=os.environ['SLURM_JOB_ID'], n_events=len(d),
                  rows=len(result), reconciliation_passed=int(rec.passed.sum()),
                  reconciliation_total=len(rec), max_abs_ic_diff=float(rec.abs_ic_diff.max()),
                  max_abs_n_diff=int(rec.n_diff.abs().max()),
                  wall_seconds=time.perf_counter()-t0,
                  peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                  sources=manifest)
    with (OUT / f'{args.mode}_manifest.json').open('x') as f:
        json.dump(report, f, indent=2)
    print(json.dumps({k: v for k, v in report.items() if k != 'sources'}, indent=2), flush=True)
    assert rec.passed.all(), 'reconciliation failed; see CSV (threshold unchanged)'


if __name__ == '__main__':
    main()
