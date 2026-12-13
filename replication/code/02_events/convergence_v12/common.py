"""Daily vector summaries adapted from monthly_base and ic_base, read-only sources."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
_fin_sys.path.insert(0, str(_fin_package.parent))
from replication.code.driver_v8.atomic import atomic_csv, atomic_parquet
from pathlib import Path
import os,json,time,resource
import numpy as np
import pandas as pd
ROOT=Path(_fin_config.resolve('data', 'derived/signal_dataset_v1'))
OUT=Path(_fin_config.resolve('repo', 'results/2026-12-03_convergence_monthly'))
PART=OUT/'parts';TABLE=OUT/'tables'
MONTHS=[f'{y}-{m:02d}' for y in range(2020,2026) for m in range(1,13)]
PERIODS={'P0':('2020-01-01','2022-07-08'),'P1':('2022-07-08','2023-03-22'),'P2a':('2023-03-22','2024-01-01'),'P2b':('2024-01-01','2025-01-01'),'P2c':('2025-01-01','2026-01-01')}
DRIVERS=['spot_dominant','perp_dominant','combined'];DBINS=['<1','>=1','all'];HORIZONS=[1,5,30]
COLS=['n','sum_D','sum_L','sum_F','F_pos','L_neg']
METRICS=['L_bps','F_bps','T_bps','L_ratio','F_ratio','T_ratio','F_positive_share','L_negative_share']
KEY=['horizon','driver','D_bin'];REPS=9999
def put(obj,path):
 p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
 if p.exists():raise FileExistsError(p)
 if not isinstance(obj,pd.DataFrame):obj=pd.DataFrame(obj)
 if p.suffix=='.parquet':atomic_parquet(obj, p,index=False)
 else:atomic_csv(obj, p,index=False)
def js(obj,path):
 text=json.dumps(obj,ensure_ascii=False,indent=2,default=lambda v:v.item() if isinstance(v,np.generic) else str(v))
 with Path(path).open('x') as f:f.write(text)
def pmask(day,p):
 a,b=PERIODS[p];return (day>=a)&(day<b)
def readmonth(m):
 assert m in MONTHS
 ep=ROOT/('lockbox_2025' if m.startswith('2025') else 'dev')/f'{m}.parquet'
 lp=ROOT/'lags_v4/K5'/f'{m}.parquet'
 e=pd.read_parquet(ep,columns=['event_id','month','day','start','sign','driver','D'])
 g=pd.read_parquet(lp,columns=['event_id','hist_ok_h1']+[f'{v}_h{h}' for h in HORIZONS for v in ['ys','yp']])
 assert not e.event_id.duplicated().any() and not g.event_id.duplicated().any()
 d=e.merge(g,on='event_id',how='left',validate='one_to_one',indicator=True,sort=False)
 assert d._merge.eq('both').all() and d[['driver','D','hist_ok_h1']].notna().all().all()
 assert d.month.eq(m).all() and d.day.str.startswith(m).all()
 assert d.driver.isin(DRIVERS[:2]+['balanced']).all() and np.isfinite(d.D).all() and d.D.gt(0).all()
 audit=dict(month=m,raw_n=len(d),matched=len(d),duplicates=0,missing=0,events=str(ep),targets=str(lp),eligible_n=int(d.hist_ok_h1.sum()))
 d=d.loc[d.hist_ok_h1].copy()
 for h in HORIZONS:
  cs=d.sign.to_numpy(float)*d[f'ys_h{h}'].to_numpy(float);cp=-d.sign.to_numpy(float)*d[f'yp_h{h}'].to_numpy(float)
  assert np.isfinite(cs).all() and np.isfinite(cp).all()
  s=d.driver.eq('spot_dominant').to_numpy();d[f'L{h}']=np.where(s,cs,cp);d[f'F{h}']=np.where(s,cp,cs)
 return d,audit
def select(d,driver,db):
 mask=d.driver.ne('balanced') if driver=='combined' else d.driver.eq(driver)
 if db=='<1':mask &= d.D.lt(1)
 if db=='>=1':mask &= d.D.ge(1)
 return d.loc[mask]
def daily(d,h):
 l=d[f'L{h}'].to_numpy();f=d[f'F{h}'].to_numpy()
 return pd.DataFrame(dict(day=d.day,n=np.ones(len(d)),sum_D=d.D,sum_L=l,sum_F=f,F_pos=f>0,L_neg=l<0)).groupby('day',sort=True)[COLS].sum().reset_index()
def values(a):
 n,den,l,f,fp,ln=np.moveaxis(a,-1,0)
 with np.errstate(divide='ignore',invalid='ignore'):return np.stack([l/n,f/n,(l+f)/n,l/den,f/den,(l+f)/den,fp/n,ln/n],axis=-1)
_weights={}
def weights(n,h,b):
 key=(n,h,b)
 if key in _weights:return _weights[key]
 rng=np.random.default_rng(20261202+10*h+500);b=min(n,b);nb=(n+b-1)//b;w=np.zeros((REPS,n))
 for off in range(0,REPS,128):
  size=min(128,REPS-off);starts=rng.integers(0,n-b+1,(size,nb));ids=(starts[:,:,None]+np.arange(b)).reshape(size,-1)[:,:n]
  np.add.at(w,(np.arange(off,off+size)[:,None],ids),1)
 if sum(v.nbytes for v in _weights.values())>160_000_000:_weights.clear()
 _weights[key]=w;return w
def summarize(a,h,block,meta):
 ar=a[COLS].to_numpy(float);s=ar.sum(0);v=values(s)
 bs=values(weights(len(ar),h,block)@ar) if len(ar) else np.full((REPS,len(METRICS)),np.nan)
 r=dict(**meta,**dict(zip(COLS,s)),observed_days=len(ar),small_sample=bool(s[0]<1000),sample_note='small sample' if s[0]<1000 else '',seed=20261202+10*h+500,block_days=block,bootstrap_reps=REPS)
 for j,k in enumerate(METRICS):
  r[k]=v[j];r[k+'_lo'],r[k+'_hi']=np.nanquantile(bs[:,j],[.025,.975]) if np.isfinite(bs[:,j]).any() else [np.nan,np.nan]
 return r
