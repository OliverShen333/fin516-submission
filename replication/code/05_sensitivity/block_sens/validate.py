"""Main-seed interval controls and output integrity, run on Slurm."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import os
import json
import hashlib
import numpy as np
import pandas as pd
import compute as c

assert os.environ.get('SLURM_JOB_ID')
checks=[]
ref=pd.read_csv(c.BASE/'results/2026-12-08_leg_data/tables/table2_legs_wide.csv',float_precision='round_trip',dtype={'sample':str})
for sample,seed,end in [('2021-2025',20261554,'2025-12'),('2026',20261256,'2026-11')]:
    cols=['event_id','day','driver']+[f'Y_{leg}_bps{s}' for leg in ['cs','cp'] for s in ['_actual','__frozen__T23','__frozen__O23']]
    frames=[]
    for month in pd.period_range('2021-01' if sample=='2021-2025' else '2026-01',end,freq='M').astype(str):
        path=c.ROOT/('wf_v21_final23/tasks' if sample=='2021-2025' else 'wf_v30_oos2026/A/signal')/(month+('_h5_trees.parquet' if sample=='2021-2025' else '_h5.parquet'))
        frames.append(c.read(path,cols))
    d=pd.concat(frames,ignore_index=True)
    d=d[d.driver.isin(['spot_dominant','perp_dominant'])].copy();d['day']=d.day.astype(str)
    ns=dict(np=np)
    c.pure('code/rerun23_lead/common.py',['samples'],ns,{'20261202+10*h':str(seed)})
    r=ref[ref.model.eq('T23')&ref.scale.eq('bps')&ref['sample'].eq(sample)].iloc[0]
    for leg,name in [('cs','spot_leg'),('cp','perp_leg')]:
        a=c.leg_moments(d,leg)
        bs=np.concatenate([c.leg_values(z) for z in ns['samples'](a,5,7)])
        ci=np.quantile(bs[:,0],[.025,.975])
        for v,key in zip(ci,['lo','hi']):
            old=r[f'{name}_ic_{key}'];err=abs(v-old)
            checks.append(dict(sample=sample,leg=name,seed=seed,block_days=7,endpoint=key,recomputed=v,reference=old,abs_diff=err,passed=bool(err<=1e-9)))

c.csv(checks,'main_seed_interval_controls.csv')
assert all(x['passed'] for x in checks)
legs=pd.read_csv(c.OUT/'tables/block_leg_metrics.csv',float_precision='round_trip',dtype={'sample':str})
leads=pd.read_csv(c.OUT/'tables/block_lead_ratio_ic.csv',float_precision='round_trip')
assert len(legs)==40 and len(leads)==60
for df,keys in [(legs,['statistic','sample','period']),(leads,['statistic','period'])]:
    assert not df.duplicated(keys+['block_days']).any()
    for _,g in df.groupby(keys):
        assert sorted(g.block_days)==c.BLOCKS and g.value.nunique()==1
    assert (df.lo<=df.hi).all() and df.seed.eq(c.SEED).all() and df.reps.eq(9999).all()
    assert np.isfinite(df[['value','lo','hi']].to_numpy()).all()
for item in pd.read_csv(c.OUT/'tables/input_manifest.csv').to_dict('records'):
    st=c.Path(item['path']).stat()
    assert st.st_size==item['bytes'] and st.st_mtime_ns==item['mtime_ns']
contain=leads[['statistic','period','block_days','value','lo','hi','denominator_ci_contains_zero']].copy()
contain['contains_one']=contain.lo.le(1)&contain.hi.ge(1)
c.csv(contain,'ratio_contains_one.csv')
summary=dict(validation_job=os.environ['SLURM_JOB_ID'],rows_legs=len(legs),rows_lead=len(leads),
    point_estimates_identical_across_blocks=True,main_seed_intervals_max_abs_diff=max(x['abs_diff'] for x in checks),
    all_tree_minus_ols_lower_bounds_positive=bool(legs[legs.statistic.str.contains('minus')].lo.gt(0).all()),
    files_sha256={str(p.relative_to(c.OUT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((c.OUT/'tables').glob('*.csv'))})
(c.OUT/'validation.json').write_text(json.dumps(summary,indent=2))
print(json.dumps(summary,indent=2))
