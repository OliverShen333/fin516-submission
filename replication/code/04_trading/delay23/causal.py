# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import analytic as _parity
from common import *
PRICE=Path(_fin_config.resolve('data', 'derived/stage2_rms_full_v1/features'))
rows=[];manifest=[]
for k,mo in enumerate(DEV_MONTHS):
 e=load([mo],'causal_'+mo);x=build(e,False,1)[FULL]
 q=pd.read_parquet(OUT/'cache'/f'{mo}.parquet');assert q.event_id.to_list()==e.event_id.to_list()
 for c in FULL:assert _parity.matches(q[c].to_numpy(float),x[c].to_numpy(float)),c
 path=PRICE/f'{mo}.parquet';f=pd.read_parquet(path,columns=['clock','spot','perp']);manifest.append(str(path))
 if k:
  prev=PRICE/f'{DEV_MONTHS[k-1]}.parquet';manifest.append(str(prev));p=pd.read_parquet(prev,columns=['clock','spot','perp'],filters=[('clock','>=',int(f.clock.iloc[0])-10)]);f=pd.concat([p,f],ignore_index=True)
 clock=f.clock.to_numpy();price=f[['spot','perp']].to_numpy();lp=np.log(price)*1e4;valid=np.isfinite(lp);last=np.maximum.accumulate(np.where(valid,np.arange(len(clock))[:,None],-1),axis=0)
 ix=np.searchsorted(clock,e.start);assert np.array_equal(clock[ix],e.start)
 endpoints=ix[:,None]+np.arange(-5,1)[None,:];assert (endpoints>=0).all()
 sources=last[endpoints];assert (sources>=0).all();assert (sources<=endpoints[:,:,None]).all();assert (clock[sources]<=e.start.to_numpy()[:,None,None]).all()
 levels=lp[sources,np.arange(2)];returns=np.diff(levels,axis=1);err=0.
 for lag in range(1,6):
  for leg,key in enumerate('sp'):err=max(err,float(abs(returns[:,5-lag,leg]*e.sign.to_numpy()-q[f'{key}{lag}_1s'].to_numpy()).max()))
 assert err<1e-9
 rows.append(dict(month=mo,n=len(e),features_exact=True,feature_count=len(FULL),latest_lag_source_minus_t=int((clock[sources]-e.start.to_numpy()[:,None,None]).max()),lag_max_error=err,causal=True))
 print('CAUSAL',mo,len(e),err,flush=True)
pd.DataFrame(rows).to_csv(HOME/'results/2026-12-05_delay23/checks/feature_causality.csv',index=False)
with (HOME/'results/2026-12-05_delay23/checks/causal_input_manifest.txt').open('x') as f:f.write('\n'.join(sorted(set(manifest)))+'\n')
