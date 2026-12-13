"""First gate: replay the original event primitives without importing their writers."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import ast, json, os, time, resource
from pathlib import Path
import numpy as np
import pandas as pd
from numba import njit

BASE=Path(_fin_config.resolve('repo', ''))
ROOT=Path(_fin_config.resolve('data', ''))
OUT=ROOT/'derived/event_def_sens_20261208'
RES=BASE/'results/2026-12-08_event_def_sens'
B=ROOT/'derived/all_months_v1/prices'
EPS=1e-10

def load(month):
 left=pd.Timestamp(month+'-01',tz='UTC');right=left+pd.offsets.MonthBegin();n=int((right-left).total_seconds());pad=3600;clock=left.value//10**9-pad+1+np.arange(n+pad,dtype=np.int64);grid=clock*1000000-1;prices=[];times=[]
 for market in ['spot','perp']:
  frames=[]
  for mo in sorted(set(pd.to_datetime(grid[[0,-1]],unit='us',utc=True).strftime('%Y-%m'))):
   path=B/mo/(market+'.parquet')
   if path.exists():frames.append(pd.read_parquet(path,columns=['grid_us','vwap1','last_us'],filters=[('grid_us','>=',int(grid[0])),('grid_us','<=',int(grid[-1]))]))
  d=pd.concat(frames).set_index('grid_us').reindex(grid);p=d.vwap1.to_numpy();prices.append(np.where(p>0,p,np.nan));tm=d.last_us.to_numpy();tm=np.where(tm>=0,tm,np.nan);tm=pd.Series(tm).ffill().to_numpy();times.append(tm)
 b=1e4*np.log(prices[1]/prices[0]);age=np.maximum((grid-times[0])/1e6,(grid-times[1])/1e6);age=np.where(np.isfinite(age),age,np.inf);return clock,b,age,pad,n

from event_kernels import feature_engine, catalogue_step

def main():
    assert os.environ.get('SLURM_JOB_ID')
    begin=time.time(); mo='2020-01'; clock,b,age,pad,n=load(mo)
    mu,s2,s3,e2,e3,reset,status=feature_engine(b,age)
    old=pd.read_parquet(ROOT/'derived/stage2_rms_full_v1/features'/f'{mo}.parquet')
    rows=[]
    for col,new in [('basis',b),('mu',mu),('sigma2',s2),('sigma3',s3),('eligible2',e2),('eligible3',e3),('reset',reset)]:
        x=new[pad:];y=old[col].to_numpy(); finite=np.isfinite(x)&np.isfinite(y)
        err=float(np.max(abs(x[finite].astype(float)-y[finite].astype(float)),initial=0))
        rows.append(dict(check='second_feature',field=col,n=len(x),max_abs_error=err,passed=bool(np.array_equal(np.isnan(x),np.isnan(y)) and err<=1e-9)))
    new=old.copy()
    for col,x in [('basis',b),('mu',mu),('sigma2',s2),('eligible2',e2),('reset',reset)]:new[col]=x[pad:]
    state=np.array([0.,0.,0.,0.,0.,0.,0.,0.,0.,-1.])
    out,state,*_=catalogue_step(new.clock.to_numpy(),new.basis.to_numpy(),new.mu.to_numpy(),new.sigma2.to_numpy(),new.eligible2.to_numpy(),new.reset.to_numpy(),new.spot.to_numpy(),new.perp.to_numpy(),state)
    starts=np.asarray([x[0] for x in out]+([state[2]] if state[0] else []),dtype=np.int64)
    ev=pd.read_parquet(ROOT/'derived/signal_dataset_v1/dev'/f'{mo}.parquet').sort_values('start').reset_index(drop=True)
    rows.append(dict(check='event_id_set',field='start',n=len(starts),max_abs_error=0 if np.array_equal(starts,ev.start) else None,passed=np.array_equal(starts,ev.start)))
    ix=np.searchsorted(new.clock,ev.start); D=abs(new.basis.to_numpy()[ix]-new.mu.to_numpy()[ix])
    rows.append(dict(check='event',field='D',n=len(ev),max_abs_error=float(abs(D-ev.D).max()),passed=bool(abs(D-ev.D).max()<=1e-9)))
    normal=new.eligible2.to_numpy()&(abs(new.basis-new.mu).to_numpy()<=2*new.sigma2.to_numpy())
    prev=np.r_[-1,np.maximum.accumulate(np.where(normal,np.arange(n),-1))[:-1]]
    lastreset=np.maximum.accumulate(np.where(new.reset,np.arange(n),-1));a=prev[ix]
    good=(a>=0)&(a>=lastreset[ix]);safe=a.clip(0)
    ws=np.where(good,-ev.sign.to_numpy()*1e4*np.log(ev.spot0.to_numpy()/new.spot.to_numpy()[safe]),np.nan)
    wp=np.where(good,ev.sign.to_numpy()*1e4*np.log(ev.perp0.to_numpy()/new.perp.to_numpy()[safe]),np.nan)
    den=np.maximum(ws,0)+np.maximum(wp,0)
    q=np.divide(np.maximum(ws,0),den,out=np.full(len(ev),np.nan),where=den>0)
    drv=np.select([q>=2/3,q<=1/3],['spot_dominant','perp_dominant'],default='balanced')
    for col,x in [('spot_push_bps',ws),('perp_push_bps',wp),('q',q),('formation_seconds',np.where(good,ev.start-new.clock.to_numpy()[safe],np.nan))]:
        y=ev[col].to_numpy();err=float(np.nanmax(abs(x-y)))
        rows.append(dict(check='event',field=col,n=len(ev),max_abs_error=err,passed=bool(np.array_equal(np.isnan(x),np.isnan(y)) and err<=1e-9)))
    rows.append(dict(check='event',field='driver',n=len(ev),max_abs_error=int(np.sum(drv!=ev.driver)),passed=bool(np.array_equal(drv,ev.driver))))
    pd.DataFrame(rows).to_csv(RES/'tables/baseline_pilot_parity.csv',index=False,float_format='%.17g')
    result=dict(month=mo,events=len(ev),all_passed=all(r['passed'] for r in rows),checks=rows,seconds=time.time()-begin,peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,job=os.environ['SLURM_JOB_ID'])
    (RES/'baseline_pilot.json').write_text(json.dumps(result,indent=2)); print(json.dumps(result),flush=True)
    assert result['all_passed'],'BASELINE GATE FAILED: stop and ask coordinator'

if __name__=='__main__':main()
