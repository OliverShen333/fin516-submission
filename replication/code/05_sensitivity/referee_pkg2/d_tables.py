"""General23 coarse |z| IC: original grid5 rows, day-block intervals."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import os,sys,json
import numpy as np,pandas as pd
from legacy import BASE,WORK,RESULT,read
sys.path.insert(0,str(BASE/'code/general23'))
import metric_kernel as mk
assert os.environ.get('SLURM_JOB_ID')
months=sys.argv[1:] or [f'2026-{i:02d}' for i in range(1,12)]
rows=[]
for folder,models in [('general_tree',['T1','T3']),('general_mlp',['M1'])]:
 d=pd.concat([read(WORK/folder/'preds'/f'{m}.parquet') for m in months],ignore_index=True)
 for leg in ['cs','cp']:
  key=f'h5_{leg}_bps'
  for model in models:
   for i,(lo,hi) in enumerate(zip([0,1,2,3,4,6],[1,2,3,4,6,np.inf])):
    s=d[d.grid5&(abs(d.z)>=lo)&(abs(d.z)<hi)];y=s[key+'_y'].to_numpy();p=s[key+'_'+model].to_numpy();l0=s[key+'_'+model+'0'].to_numpy()
    a,flags=mk.daily(s.day.to_numpy(),y,p,l0)
    rr,detail=mk.summarize(a,5,7,{})
    r=next(r for r in rr if r['metric']=='ic')
    rows.append(dict(sample='2026' if len(months)==11 else 'pilot',horizon=5,leg=leg,scale='bps',model=model,subset='grid5',z_bin=i,z_lo=lo,z_hi=hi,n=len(s),days=s.day.nunique(),ic=r['value'],ic_lo=r['ci_lo'],ic_hi=r['ci_hi'],bootstrap=9999,block=7,seed=20261654))
pd.DataFrame(rows).to_csv(RESULT/'tables'/('D_general_2026.csv' if len(months)==11 else 'D_general_pilot.csv'),index=False)
