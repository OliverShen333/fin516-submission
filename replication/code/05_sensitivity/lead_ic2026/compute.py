"""Frozen predictions only; run numerical work inside Slurm."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
"""Read-only frozen prediction reuse; numerical work requires Slurm."""
import ast
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd

BASE = Path(_fin_config.resolve('repo'))
OUT = BASE / 'results/2026-12-07_lead_ic2026'
ROOT = Path(_fin_config.resolve('data','derived/signal_dataset_v1'))
WORK = ROOT.parent / 'wf_v34_referee_pkg2'
REF = BASE / 'results/2026-12-05_rerun23_lead_stability/tables'
SEED = 20261212
TARGETS = ['Y_cs_norm', 'Y_cp_norm', 'Y_cs_bps', 'Y_cp_bps']
GROUPS = ['perp_dominant', 'spot_dominant']

def engines(seed):
    from functools import partial
    from kernels import evaluate
    from lead_metrics import evaluate as r2
    return partial(evaluate,seed=seed),r2

def write(df, name):
    path = OUT / 'tables' / name
    assert not path.exists(), path
    df.to_csv(path, index=False)

def main():
    assert os.environ.get('SLURM_JOB_ID'), 'Slurm required'
    ic, r2 = engines(SEED)
    oldic, _ = engines(20261252)
    reference_ic = pd.read_csv(REF / 'A_period_ic_directions.csv')
    reference_levels = pd.read_csv(REF / 'A_period_ic_levels.csv')
    reference_r2 = pd.read_csv(BASE / 'results/2026-12-06_referee_pkg2/tables/A_lead_2026.csv')
    dirs, levels, r2rows, checks, inputs, events, hist, histlevels = [], [], [], [], [], [], [], []
    def compare(label, new, old, columns):
        for col in columns:
            a, b = float(new[col]), float(old[col])
            checks.append(dict(check=label, subset=new['subset'], column=col,
                               recomputed=a, reference=b, abs_diff=abs(a-b),
                               tolerance=1e-9, passed=abs(a-b)<=1e-9))
    for year in [2026, 2025]:
        for group in GROUPS:
            frames = []
            for i in range(1, 12 if year == 2026 else 13):
                m = f'{year}-{i:02d}'
                folder = 'wf_v8_perp_dom' if group == 'perp_dominant' else 'wf_v8_spot_dom'
                path = (WORK / 'lead' / group / m / 'tasks' / f'{m}_h5_main_preds.parquet'
                        if year == 2026 else ROOT / folder / 'tasks' / f'{m}_h5_main_preds.parquet')
                cols = ['event_id', 'day'] + [t+s for t in TARGETS for s in ['_actual', '_L0', '_B1s_own', '_B1s']]
                d = pd.read_parquet(path, columns=cols)
                epath = ROOT / f'lockbox_{year}' / f'{m}.parquet'
                e = pd.read_parquet(epath, columns=['event_id', 'driver'])
                assert d.event_id.is_unique and e.event_id.is_unique
                n = len(d)
                d = d.merge(e, on='event_id', validate='one_to_one')
                assert len(d) == n and d.driver.eq(group).all()
                assert d.day.str.startswith(m).all()
                assert np.isfinite(d[cols[2:]].to_numpy()).all()
                record = dict(year=year, subset=group, month=m, n=n, prediction_path=str(path), metadata_path=str(epath))
                if year == 2026:
                    provenance = json.loads((path.parent.parent / 'DONE.json').read_text())
                    expected = [str(pd.Period(m, 'M')-j) for j in range(12,0,-1)]
                    assert provenance['train'] == expected and provenance['group'] == group and provenance['mode'] == 'lead'
                    record.update(fit_job=provenance['job'], train=','.join(expected), source=provenance['source'])
                inputs.append(record)
                frames.append(d)
            df = pd.concat(frames, ignore_index=True)
            assert df.event_id.is_unique
            meta = dict(feature_set='legacy', version='B', subset=group, canonical_period=str(year) if year==2026 else 'P2c',
                        small_sample=len(df)<1000, sample_note='', period_scheme='2026' if year==2026 else 'paper5',
                        period=str(year) if year==2026 else 'P2c', all_B_equals_A=False, sample=str(year))
            li, di = (ic if year==2026 else oldic)(df, 5, meta)
            li = [r for r in li if r['target_scale']=='bps']
            row = next(r for r in di if r['target_scale']=='bps')
            if year == 2026:
                dirs.append(row); levels.extend(li)
                out, _ = r2(df, 5, 'K5', 'B', 'sample', group)
                rr = next(r for r in out if r['target_scale']=='bps')
                rr['sample']='2026'; r2rows.append(rr)
                ref = reference_r2.query("version=='B' and horizon==5 and target_scale=='bps' and sample=='2026' and subset==@group").iloc[0]
                compare('2026_R2_and_n', rr, ref, ['n','n_days','inc_spot','inc_perp','ratio'])
            else:
                hist.append(row); histlevels.extend(li)
                ref = reference_ic.query("feature_set=='legacy' and version=='B' and horizon==5 and target_scale=='bps' and period_scheme=='paper5' and period=='P2c' and subset==@group").iloc[0]
                compare('2025_P2c_IC', row, ref, ['n','delta_ic_spot','delta_ic_perp','ratio','diff_ci_lo','diff_ci_hi','ratio_ci_lo','ratio_ci_hi'])
                for lr in li:
                    reflev=reference_levels
                    reflev=reflev[(reflev.feature_set=='legacy')&(reflev.version=='B')&(reflev.horizon==5)&(reflev.target_scale=='bps')&(reflev.period_scheme=='paper5')&(reflev.period=='P2c')&(reflev.subset==group)&(reflev.target==lr['target'])].iloc[0]
                    compare('2025_P2c_levels_'+lr['target'], lr, reflev, ['base_ic','full_ic','delta_ic','base_ic_ci_lo','base_ic_ci_hi','full_ic_ci_lo','full_ic_ci_hi'])
            events.append(dict(sample=str(year), subset=group, n=len(df), n_days=df.day.nunique(), min_day=df.day.min(), max_day=df.day.max(), event_id_sha256=hashlib.sha256(pd.util.hash_pandas_object(df.event_id,index=False).to_numpy().tobytes()).hexdigest()))
            print(year, group, row, flush=True)
    write(pd.DataFrame(dirs).reindex(columns=list(reference_ic.columns)+['sample']), 'lead_ic_2026.csv')
    write(pd.DataFrame(levels).reindex(columns=list(reference_levels.columns)+['sample']), 'lead_ic_levels_2026.csv')
    write(pd.DataFrame(r2rows), 'recomputed_r2_2026.csv')
    write(pd.DataFrame(hist), 'recomputed_ic_P2c.csv')
    write(pd.DataFrame(histlevels), 'recomputed_ic_levels_P2c.csv')
    write(pd.DataFrame(checks), 'reconciliation.csv')
    write(pd.DataFrame(inputs), 'input_manifest.csv')
    write(pd.DataFrame(events), 'event_checks.csv')
    # Historical 2021–2025 values are copied, never recomputed (except required P2c control).
    sel=(reference_ic.feature_set=='legacy')&(reference_ic.version=='B')&(reference_ic.horizon==5)&(reference_ic.target_scale=='bps')&(reference_ic.period_scheme=='paper5')&reference_ic.subset.isin(GROUPS)
    write(reference_ic[sel].assign(paper_period=lambda x:x.period.map({'P0':'P1','P1':'P2','P2a':'P3a','P2b':'P3b','P2c':'P3c'})), 'historical_ic_reference.csv')
    sourcefiles=['code/referee_pkg2/legacy.py','code/referee_pkg2/tables.py','code/driver_v8/refit.py','code/driver_v8/analyze.py','code/rerun23_lead/ic_increment.py','code/rerun23_lead/common.py','code/final23_models/common.py','code/regime_v9/common.py','code/lead_ic2026/compute.py']
    audit=dict(job=os.environ['SLURM_JOB_ID'],seed_2026=SEED,seed_historical=20261252,reps=9999,block_days=7,all_checks_passed=all(r['passed'] for r in checks),source_sha256={p:hashlib.sha256((BASE/p).read_bytes()).hexdigest() for p in sourcefiles})
    (OUT/'audit.json').write_text(json.dumps(audit,indent=2))
    assert audit['all_checks_passed'], 'Reconciliation failed; inspect unchanged checks.'

if __name__=='__main__':
    main()
