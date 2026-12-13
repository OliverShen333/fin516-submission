# Resolve all research paths through the public package configuration.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / 'config.py').is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
_fin_sys.path.insert(0, str(_fin_package.parent))
from replication.code.driver_v8.atomic import atomic_csv, atomic_parquet
_fin_sys.path.insert(0, str(_fin_package.parent))
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT=Path(_fin_config.resolve('data', 'derived/signal_dataset_v1'))
OUT=Path(_fin_config.resolve('repo', 'results/2026-12-02_regime_variation'))
TABLES=OUT/'tables';PARTS=OUT/'parts';PARTS.mkdir(parents=True, exist_ok=True)
MONTHS=[f'{y}-{m:02d}' for y in range(2021,2026) for m in range(1,13)]
TARGETS=['Y_cs_norm','Y_cp_norm','Y_cs_bps','Y_cp_bps','Y_diff_norm']
PERIODS={'P0':('2021-01-01','2022-07-08'),'P1':('2022-07-08','2023-03-22'),'P2':('2023-03-22','2026-01-01'),'P2a':('2023-03-22','2024-01-01'),'P2b':('2024-01-01','2025-01-01'),'P2c':('2025-01-01','2026-01-01')}
PAIRS=[('P1','P0'),('P2','P1'),('P2','P0'),('P2a','P0'),('P2b','P0'),('P2c','P0')]
GROUPS=['DEV','DRV','RECENT1S','SPOT_LAGS','PERP_LAGS','STATE']
METRICS=['r2','ic','rank_ic','quintile_spread']
REPS=9999
def mask(df,p):
    a,b=PERIODS[p];day=df.day.astype(str).to_numpy();return (day>=a)&(day<b)
def readpred(mode,h,columns=None):
    base=ROOT/('wf_v9_K5S_'+mode)/'tasks'
    return pd.concat([pd.read_parquet(base/f'{m}_h{h}_main_preds.parquet',columns=columns) for m in MONTHS],ignore_index=True)
def write(df,name,h=None):
    if not isinstance(df,pd.DataFrame):df=pd.DataFrame(df)
    path=(PARTS/f'{name}_h{h}.csv') if h is not None else (TABLES/f'{name}.csv')
    if path.exists():raise FileExistsError(path)
    atomic_csv(df, path,index=False)
def squared(a,b):return np.square(a-b).astype('float64')
def sums_by_day(df,arrays):
    days,idx=np.unique(df.day.astype(str).to_numpy(),return_inverse=True)
    return days,np.column_stack([np.bincount(idx,weights=np.asarray(a,float),minlength=len(days)) for a in arrays])
def samples(a,h,rng=None):
    """Fixed-length noncircular 7 observed-day moving blocks, sequential batches."""
    if rng is None:rng=np.random.default_rng(20261202+10*h)
    n=len(a);block=min(7,n);nb=(n+block-1)//block
    for offset in range(0,REPS,128):
        size=min(128,REPS-offset)
        starts=rng.integers(0,n-block+1,size=(size,nb))
        ids=(starts[:,:,None]+np.arange(block)).reshape(size,-1)[:,:n]
        yield a[ids].sum(axis=1)
def boot(a,h,rng=None):return np.concatenate(list(samples(a,h,rng)))
def ci(x):return np.nanquantile(x,[.025,.975])
def corr(n,sx,sy,sxx,syy,sxy):
    den=np.maximum(n*sxx-sx*sx,0)*np.maximum(n*syy-sy*sy,0)
    return np.divide(n*sxy-sx*sy,np.sqrt(den),out=np.full(np.shape(den),np.nan),where=den>0)
def metric_values(s):
    n,x,y,xx,yy,xy,se,st,rx,ry,rxx,ryy,rxy,hy,hn,ly,ln=np.moveaxis(s,-1,0)
    return np.stack([1-se/st,corr(n,x,y,xx,yy,xy),corr(n,rx,ry,rxx,ryy,rxy),hy/hn-ly/ln],axis=-1)
def daily_metrics(df,target,layer):
    y=df[target+'_actual'].to_numpy();x=df[target+'_'+layer].to_numpy();l0=df[target+'_L0'].to_numpy()
    rx=rankdata(x);ry=rankdata(y)
    q=pd.qcut(pd.Series(x),5,labels=False,duplicates='drop').to_numpy();lo=q==np.nanmin(q);hi=q==np.nanmax(q)
    x=x.astype(float);y=y.astype(float)
    return sums_by_day(df,[np.ones(len(df)),x,y,x*x,y*y,x*y,squared(df[target+'_actual'].to_numpy(),df[target+'_'+layer].to_numpy()),squared(df[target+'_actual'].to_numpy(),l0),rx,ry,rx*rx,ry*ry,rx*ry,y*hi,hi,y*lo,lo])[1]
def r1(earlier,later,interval):
    rel=(later-earlier)/abs(earlier) if earlier!=0 else np.nan
    label='change' if np.isfinite(rel) and abs(rel)>=.1 and (interval[0]>0 or interval[1]<0) else 'no change'
    return rel,label
def r3(d0,d1,x,change):
    if change!='change':return 'not applicable'
    if d0!=0 and abs(x-d0)/abs(d0)<=.1:return 'temporary'
    if min(d0,d1)<x<max(d0,d1):return 'partially permanent'
    if (x-d0)*(d1-d0)<0:return 'beyond P0 in the opposite direction'
    return 'permanent at or beyond P1'
def r4(wf,loo):
    ratio=loo/wf if wf!=0 else np.nan
    if wf<=0 or not np.isfinite(ratio):label='undetermined'
    elif ratio>=.9:label='transferable'
    elif ratio<=.5:label='not transferable'
    else:label='partially transferable'
    return ratio,label
