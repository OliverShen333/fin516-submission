"""Recompute existing G23 IC independently; do not refit or alter G23."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
from common import *
from run import OUT,RES,js
old=OUT.parent/'wf_v23_general23';key='h5_cs_bps'
p=pd.concat([pd.read_parquet(old/'preds'/f'{y}-{m:02d}.parquet',columns=['grid5','z',key+'_y',key+'_L0',key+'_T1']) for y in range(2021,2026) for m in range(1,13)],ignore_index=True)
t=pd.read_csv(RES.parent/'2026-12-05_general23/tables/period_metrics.csv.gz');rows=[]
for model in ['L0','T1']:
 for lo,hi in [(0,1),(1,2),(2,3),(3,4),(4,6),(6,np.inf)]:
  label=f'[{lo},{hi if np.isfinite(hi) else "inf"})';mask=p.grid5.to_numpy(bool)&(abs(p.z.to_numpy())>=lo)&(abs(p.z.to_numpy())<hi)
  x=p.loc[mask,key+'_'+model].to_numpy(float);y=p.loc[mask,key+'_y'].to_numpy(float);ic=float(np.corrcoef(x,y)[0,1])
  q=t[(t.model==model)&(t.horizon==5)&(t.leg=='cs')&(t.scale=='bps')&(t.subset=='grid5')&(t.axis=='zc')&(t.period=='ALL')&(t.bin==label)&(t.metric=='ic')]
  v=float(q.value.iloc[0]);rows.append(dict(model=model,bin=label,recomputed=ic,existing=v,error=abs(ic-v),passed=abs(ic-v)<1e-6))
js(RES/'tables/g23_parity.json',rows);assert all(r['passed'] for r in rows)
