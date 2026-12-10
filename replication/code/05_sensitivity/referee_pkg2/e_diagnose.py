# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import os,json
import numpy as np,pandas as pd
from legacy import BASE,ROOT,WORK,RESULT,read,eventpath
assert os.environ.get('SLURM_JOB_ID')
rows=[];bad=[]
for m in ['2025-12']+[f'2026-{i:02d}' for i in range(1,12)]:
 lag=read(ROOT/'lags_v4/K5'/f'{m}.parquet');ev=read(eventpath(m),columns=['event_id','start','day']);z=ev.merge(lag,on='event_id',validate='one_to_one')
 for h in [1,5,10,30,60]:
  for leg in ['s','p']:
   col=f'y{leg}_h{h}';mask=~np.isfinite(z[col]);rows.append(dict(source='input',month=m,horizon=h,column=col,n=len(z),nonfinite=int(mask.sum()),qualified_nonfinite=int((mask&z.hist_ok_h1&z[f'hist_ok_h{h}']).sum())))
   if mask.any():bad.append(z.loc[mask,['event_id','start','day','hist_ok_h1',f'hist_ok_h{h}',col]].assign(month=m,horizon=h,column=col))
 if m.startswith('2026'):
  p=read(WORK/'horizon/all'/m/'tasks'/f'{m}_h60_main_preds.parquet')
  for col in [c for c in p if c.startswith('Y_')]:rows.append(dict(source='prediction',month=m,horizon=60,column=col,n=len(p),nonfinite=int((~np.isfinite(p[col])).sum())))
pd.DataFrame(rows).to_csv(RESULT/'tables/E_nonfinite_diagnosis.csv',index=False)
if bad:pd.concat(bad,ignore_index=True).to_csv(RESULT/'tables/E_nonfinite_input_rows.csv',index=False)
print(pd.DataFrame(rows).query('nonfinite>0').to_string(index=False))
