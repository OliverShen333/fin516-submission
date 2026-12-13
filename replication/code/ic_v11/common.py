"""Adapted from monthly_v10/common.py and regime_v9/common.py; inputs read only."""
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
from scipy.stats import rankdata
ROOT=Path(_fin_config.resolve('data', 'derived/signal_dataset_v1'))
OUT=Path(_fin_config.resolve('repo', 'results/2026-12-02_ic_metrics'))
PART=OUT/'parts'; TABLE=OUT/'tables'
MONTHS=[f'{y}-{m:02d}' for y in range(2021,2026) for m in range(1,13)]
PERIODS={'P0':('2021-01-01','2022-07-08'),'P1':('2022-07-08','2023-03-22'),'P2':('2023-03-22','2026-01-01'),'P2a':('2023-03-22','2024-01-01'),'P2b':('2024-01-01','2025-01-01'),'P2c':('2025-01-01','2026-01-01')}
DRIVERS=['spot_dominant','perp_dominant','combined']; DBINS=['<1','>=1','all']; ROLES=['leader','follower']; SCALES=['bps','norm']
KEY=['horizon','driver','D_bin','role','scale']
METRICS=['r2_train','r2_centered','ic','ic2','rank_ic','quintile_spread','hit_rate','calib_slope','x_zero_share']
COLS=['n','x','y','xx','yy','xy','sse','l0_sse','rx','ry','rxx','ryy','rxy','hy','hn','ly','ln','hit','nonzero_y','zero_y','zero_x','l0','l0_sq','y_l0']
REPS=9999
def put(obj,path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():raise FileExistsError(path)
    if not isinstance(obj,pd.DataFrame):obj=pd.DataFrame(obj)
    if path.suffix=='.parquet':atomic_parquet(obj, path,index=False)
    else:atomic_csv(obj, path,index=False)
def js(obj,path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x') as f:json.dump(obj,f,ensure_ascii=False,indent=2)
def pmask(day,p):
    a,b=PERIODS[p];return (day>=a)&(day<b)
def squared(a,b):return np.square(a-b).astype('float64')
def div(a,b):
    a,b=np.broadcast_arrays(a,b);return np.divide(a,b,out=np.full(a.shape,np.nan),where=b!=0)
def corr(n,x,y,xx,yy,xy):
    return div(n*xy-x*y,np.sqrt(np.maximum(n*xx-x*x,0)*np.maximum(n*yy-y*y,0)))
def values(s):
    n,x,y,xx,yy,xy,se,st,rx,ry,rxx,ryy,rxy,hy,hn,ly,ln,hit,ny,zy,zx,l0,ll,yl=np.moveaxis(s,-1,0)
    ic=corr(n,x,y,xx,yy,xy)
    return np.stack([1-div(se,st),1-div(se,yy-div(y*y,n)),ic,ic*ic,corr(n,rx,ry,rxx,ryy,rxy),div(hy,hn)-div(ly,ln),div(hit,ny),div(xy-div(x*y,n),xx-div(x*x,n)),div(zx,n)],axis=-1)
def readmonth(m,h,audit=None):
    assert m in MONTHS
    path=ROOT/'wf_v9_K5S_roll/tasks'/f'{m}_h{h}_main_preds.parquet'
    ep=ROOT/('lockbox_2025' if m.startswith('2025') else 'dev')/f'{m}.parquet'
    cols=['event_id','day','month','driver','D']+[f'Y_{l}_{s}_{v}' for l in ['cs','cp'] for s in SCALES for v in ['actual','L0','FULL1s']]
    p=pd.read_parquet(path,columns=cols);e=pd.read_parquet(ep,columns=['event_id','driver','D'])
    assert not p.event_id.duplicated().any() and not e.event_id.duplicated().any()
    assert p.month.eq(m).all() and p.day.str.startswith(m).all()
    d=p.drop(columns=['driver','D']).merge(e,on='event_id',how='left',validate='one_to_one',sort=False,indicator=True)
    assert d._merge.eq('both').all() and d[['driver','D']].notna().all().all()
    assert np.array_equal(d.event_id,p.event_id) and np.array_equal(d.driver,p.driver) and np.array_equal(d.D,p.D)
    assert d.driver.isin(['spot_dominant','perp_dominant','balanced']).all() and np.isfinite(d.D).all()
    if audit is not None:audit.append(dict(month=m,horizon=h,n=len(d),matched=len(d),missing=0,duplicates=0,prediction=str(path),events=str(ep)))
    return d.drop(columns='_merge')
def select(df,d,b,r,s):
    mask=df.driver.ne('balanced') if d=='combined' else df.driver.eq(d)
    if b=='<1':mask &= df.D.lt(1)
    elif b=='>=1':mask &= df.D.ge(1)
    z=df.loc[mask];cs=z.driver.eq('spot_dominant').to_numpy()
    if r=='follower':cs=~cs
    if r in ['cs','cp']:cs=np.full(len(z),r=='cs')
    v=[np.where(cs,z[f'Y_cs_{s}_{k}'].to_numpy(),z[f'Y_cp_{s}_{k}'].to_numpy()) for k in ['actual','FULL1s','L0']]
    return z.day.to_numpy(),*v
def daily(day,y0,x0,l00):
    n=len(y0)
    if not n:return pd.DataFrame(columns=['day']+COLS),dict(quintile_groups=0,zero_variance_x=True,zero_variance_y=True)
    assert np.isfinite(y0).all() and np.isfinite(x0).all() and np.isfinite(l00).all()
    rx=rankdata(x0);ry=rankdata(y0);q=pd.qcut(pd.Series(x0),5,labels=False,duplicates='drop').to_numpy()
    valid=q[np.isfinite(q)];lo=q==valid.min() if len(valid) else np.zeros(n,bool);hi=q==valid.max() if len(valid) else np.zeros(n,bool)
    x=x0.astype(float);y=y0.astype(float);l0=l00.astype(float)
    arrays=[np.ones(n),x,y,x*x,y*y,x*y,squared(y0,x0),squared(y0,l00),rx,ry,rx*rx,ry*ry,rx*ry,y*hi,hi,y*lo,lo,(y!=0)&(x!=0)&(np.sign(x)==np.sign(y)),y!=0,y==0,x==0,l0,l0*l0,y*l0]
    days,idx=np.unique(day,return_inverse=True)
    a=np.column_stack([np.bincount(idx,weights=np.asarray(v,float),minlength=len(days)) for v in arrays])
    out=pd.DataFrame(a,columns=COLS);out.insert(0,'day',days)
    return out,dict(quintile_groups=len(np.unique(valid)),zero_variance_x=bool(np.ptp(x)==0),zero_variance_y=bool(np.ptp(y)==0))
_weights={}
def weights(n,h,block):
    key=(n,h,block)
    if key in _weights:return _weights[key]
    rng=np.random.default_rng(20261202+10*h);b=min(n,block);nb=(n+b-1)//b
    w=np.zeros((REPS,n),dtype=float)
    for off in range(0,REPS,128):
        size=min(128,REPS-off);starts=rng.integers(0,n-b+1,(size,nb));ids=(starts[:,:,None]+np.arange(b)).reshape(size,-1)[:,:n]
        np.add.at(w,(np.arange(off,off+size)[:,None],ids),1)
    if sum(v.nbytes for v in _weights.values())>160_000_000:_weights.clear()
    _weights[key]=w;return w
def summarize(a,h,block,meta):
    ar=a[COLS].to_numpy(float);s=ar.sum(0);v=values(s)
    bs=values(weights(len(ar),h,block)@ar) if len(ar) else np.full((REPS,len(METRICS)),np.nan)
    rows=[];n=int(s[0])
    for j,m in enumerate(METRICS):
        lo,hi=np.nanquantile(bs[:,j],[.025,.975]) if np.isfinite(bs[:,j]).any() else [np.nan,np.nan]
        rows.append(dict(**meta,metric=m,value=v[j],ci_lo=lo,ci_hi=hi,n=n,small_sample=n<1000,sample_note='small sample' if n<1000 else '',y_zero_n=int(s[19]),x_zero_n=int(s[20]),x_zero_share=float(div(s[20],s[0])),hit_denominator=int(s[18]),interval_scope='Intervals exclude rank and group-estimation uncertainty' if m in ['rank_ic','quintile_spread'] else 'Fully re-estimated from daily sufficient statistics',bootstrap_reps=REPS,block_days=block,seed=20261202+10*h))
    detail=dict(**meta,n=n,sse=s[6],sst_l0=s[7],sst_cell=s[4]-div(s[2]*s[2],s[0]),y_mean=div(s[2],s[0]),l0_mean=div(s[21],s[0]))
    detail.update({m:v[j] for j,m in enumerate(METRICS)})
    return rows,detail
