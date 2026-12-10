"""Independent-period uncertainty correction and descriptive hour/lag references."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import os,json
import numpy as np
import pandas as pd
from compute import BASE,OUT,PERIODS,GROUPS,load,save,decomposition,SOURCES
assert os.environ.get('SLURM_JOB_ID')
assert (OUT/'tables/C_decomposition.csv').exists(),'main IC tables must finish first'
d=pd.concat([load(m)[0] for m in pd.period_range('2021-01','2026-11',freq='M').astype(str)],ignore_index=True)
decomposition(d,independent=True)
rows=[]
for sample,(lo,hi) in PERIODS.items():
    z=d[d.day.ge(lo)&d.day.lt(hi)].copy();z['hour_utc']=pd.to_datetime(z.start,unit='s',utc=True).dt.hour
    for hour,q in z.groupby('hour_utc'):
        for group in ['combined']+GROUPS:
            u=q if group=='combined' else q[q.driver.eq(group)]
            rows.append(dict(sample=sample,hour_utc=hour,group=group,n=len(u),period_n=len(z),period_share=len(u)/len(z),within_hour_share=len(u)/len(q),ic_spot=np.corrcoef(u.x_spot,u.y_spot)[0,1],ic_perp=np.corrcoef(u.x_perp,u.y_perp)[0,1],ic_leading=np.corrcoef(u.x_leading,u.y_leading)[0,1],ic_following=np.corrcoef(u.x_following,u.y_following)[0,1]))
hourly=pd.DataFrame(rows);save(hourly,'F_hourly_ic_composition.csv')
assert hourly[hourly.group.eq('combined')].groupby('sample').n.sum().equals(hourly.groupby('sample').period_n.first())
ref=pd.read_csv(BASE/'results/2026-12-05_rerun23_lead_stability/tables/A_period_r2.csv')
ref=ref[(ref.feature_set=='legacy')&(ref.version=='B')&(ref.horizon==5)&(ref.target_scale=='bps')&(ref.period_scheme=='paper5')&ref.subset.isin(GROUPS)].copy()
ref['sample']=ref.period.map({'P0':'P1','P1':'P2','P2a':'P3a','P2b':'P3b','P2c':'P3c'})
oo=pd.read_csv(BASE/'results/2026-12-06_referee_pkg2/tables/A_lead_2026.csv')
oo=oo[(oo.version=='B')&(oo.horizon==5)&(oo.target_scale=='bps')&(oo.period=='2026')&oo.subset.isin(GROUPS)].copy();oo['sample']='2026'
cols=['sample','subset','n','inc_spot','inc_perp','diff','ratio']
save(pd.concat([ref[ref['sample'].notna()][cols],oo[cols]],ignore_index=True),'E_figure3_reference_all_periods.csv')
with (OUT/'supplement_manifest.json').open('x') as f:json.dump(dict(job_id=os.environ['SLURM_JOB_ID'],sources=SOURCES,n=len(d),correction='Independent nonoverlapping period resamples use sequential draws from one RNG seeded 20261752; group resamples stay paired within each period; original C_decomposition.csv retained, point estimates identical.'),f,indent=2)
print('SUPPLEMENT PASSED',len(d),flush=True)
