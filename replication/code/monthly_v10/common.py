"""Adapted from regime_v9/common.py; read-only inputs, new outputs only."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
_fin_sys.path.insert(0, str(_fin_package.parent))
from replication.code.driver_v8.atomic import atomic_csv, atomic_parquet
_fin_sys.path.insert(0, str(_fin_package.parent))
from pathlib import Path
import os, json, time, resource
import numpy as np
import pandas as pd
ROOT=Path(_fin_config.resolve('data', 'derived/signal_dataset_v1'))
OUT=Path(_fin_config.resolve('repo', 'results/2026-12-02_monthly_consistency'))
PART=OUT/'parts'; TABLE=OUT/'tables'
MONTHS=[f'{y}-{m:02d}' for y in range(2021,2026) for m in range(1,13)]
PERIODS={'P0':('2021-01-01','2022-07-08'),'P1':('2022-07-08','2023-03-22'),'P2':('2023-03-22','2026-01-01'),'P2a':('2023-03-22','2024-01-01'),'P2b':('2024-01-01','2025-01-01'),'P2c':('2025-01-01','2026-01-01')}
KEY=['horizon','driver','D_bin','role','scale']
DRIVERS=['spot_dominant','perp_dominant','combined']
DBINS=['<1','>=1','all']; ROLES=['leader','follower']; SCALES=['bps','norm']
REPS=9999
CELLS=[dict(horizon=h,driver=d,D_bin=b,role=r,scale=s) for h in [1,5] for d in DRIVERS for b in DBINS for r in ROLES for s in SCALES]
def put(df,path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():raise FileExistsError(path)
    if not isinstance(df,pd.DataFrame):df=pd.DataFrame(df)
    if path.suffix=='.parquet':atomic_parquet(df, path,index=False)
    else:atomic_csv(df, path,index=False)
def js(obj,path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x') as f:json.dump(obj,f,ensure_ascii=False,indent=2)
def squared(a,b):return np.square(a-b).astype('float64')
def score(s):return 1-s[...,1]/s[...,2]
def bootstrap(a,h,block):
    rng=np.random.default_rng(20261202+10*h);n=len(a)
    if not n:return np.full(REPS,np.nan)
    block=min(block,n);nb=(n+block-1)//block;values=[]
    for offset in range(0,REPS,128):
        size=min(128,REPS-offset);starts=rng.integers(0,n-block+1,size=(size,nb))
        ids=(starts[:,:,None]+np.arange(block)).reshape(size,-1)[:,:n]
        values.append(score(a[ids].sum(axis=1)))
    return np.concatenate(values)
def interval(a,h,block):
    bs=bootstrap(a,h,block)
    return np.nanquantile(bs,[.025,.975]) if np.isfinite(bs).any() else [np.nan,np.nan]
def summary(a,h,block):
    s=a.sum(axis=0);lo,hi=interval(a,h,block)
    return dict(n=int(s[0]),sse=s[1],l0_sse=s[2],r2=score(s) if s[2]>0 else np.nan,ci_lo=lo,ci_hi=hi,small_sample=bool(s[0]<1000),sample_note='small sample' if s[0]<1000 else '')
def periodmask(day,p):
    a,b=PERIODS[p];return (day>=a)&(day<b)
def monthnum(month):return np.array([(int(m[:4])-2021)*12+int(m[5:])-1 for m in month],float)
def slope(x,y,w):
    sw=w.sum(axis=-1);xm=(x*w).sum(axis=-1)/sw;ym=(y*w).sum(axis=-1)/sw
    den=(w*(x-xm[...,None])**2).sum(axis=-1)
    num=(w*(x-xm[...,None])*(y-ym[...,None])).sum(axis=-1)
    return np.divide(num,den,out=np.full(np.shape(den),np.nan),where=den>0)
