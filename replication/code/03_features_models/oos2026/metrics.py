"""Frozen point definitions plus preregistered moving-day block intervals."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
from pipeline.protocol import BLOCK_DAYS_MONTH
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from safety import BASE
import sys
sys.path.insert(0,str(BASE/'code/final23_models'))
from evaluate import moments, metrics as original_metrics, role_arrays as legacy_role_arrays

NAMES=['ic','rank_ic','r2_centered','r2_train','quintile_spread','hit_rate','slope']

def role_arrays(df,role,scale,model=None,scheme='frozen'):
    if role in ['spot_leg','perp_leg']:
        leg='cs' if role=='spot_leg' else 'cp'
        suffix='_actual' if model is None else '_L0' if model=='L0' else f'__{scheme}__{model}'
        return df[f'Y_{leg}_{scale}'+suffix].to_numpy(float)
    return legacy_role_arrays(df,role,scale,model,scheme)

def values(s):
    a=original_metrics(s)
    n,y,yy,x,xx,xy=np.moveaxis(s[...,:6],-1,0)
    with np.errstate(divide='ignore',invalid='ignore'):
        slope=(xy-x*y/n)/(xx-x*x/n)
    return np.concatenate([a,slope[...,None]],axis=-1)

def weights(nd,h,block=BLOCK_DAYS_MONTH,seed=None):
    rng=np.random.default_rng(20261206+h*10 if seed is None else seed)
    b=min(block,nd);nb=(nd+b-1)//b
    starts=rng.integers(0,nd-b+1,size=(9999,nb))
    ix=(starts[:,:,None]+np.arange(b)).reshape(9999,-1)[:,:nd]
    w=np.zeros((9999,nd),dtype=np.int16)
    np.add.at(w,(np.arange(9999)[:,None],ix),1)
    return w

def daily(df,arrays):
    days,di=np.unique(df.day.astype(str).to_numpy(),return_inverse=True)
    return days,np.column_stack([np.bincount(di,weights=np.asarray(a,float),minlength=len(days)) for a in arrays])

def estimate(df,y,x,l0,h,block=BLOCK_DAYS_MONTH,seed=None):
    valid=np.isfinite(y)&np.isfinite(x)&np.isfinite(l0)
    df=df.loc[valid]; y=y[valid];x=x[valid];l0=l0[valid]
    if len(y)<2:return {},np.full((9999,7),np.nan)
    ds,a=daily(df,moments(y,x,l0));v=values(a.sum(0));bs=values(weights(len(ds),h,block,seed)@a)
    lo,hi=np.nanquantile(bs,[.025,.975],axis=0)
    out=dict(n=len(y),days=len(ds),block_days=block,seed=20261206+h*10 if seed is None else seed,reps=9999)
    for j,name in enumerate(NAMES):out.update({name:v[j],name+'_lo':lo[j],name+'_hi':hi[j]})
    return out,bs

def series(df,h,protocol,month,subsets=None,block=BLOCK_DAYS_MONTH):
    rows=[];paired=[]
    masks=subsets or [('combined',df.driver.isin(['spot_dominant','perp_dominant']).to_numpy()),('spot_dominant',(df.driver=='spot_dominant').to_numpy()),('perp_dominant',(df.driver=='perp_dominant').to_numpy()),('balanced',(df.driver=='balanced').to_numpy())]
    for group,mask in masks:
        d=df.loc[mask]
        if len(d)<2:continue
        for role in (['spot_leg','perp_leg'] if group=='balanced' else ['leading','following']):
            for scale in ['norm','bps']:
                y=role_arrays(d,role,scale);l0=role_arrays(d,role,scale,'L0');draws={};pts={}
                for model in ['O23','T23','N23']:
                    x=role_arrays(d,role,scale,model)
                    r,b=estimate(d,y,x,l0,h,block);rows.append(dict(protocol=protocol,month=month,horizon=h,driver=group,role=role,scale=scale,model=model,**r));draws[model]=b;pts[model]=r
                for left,right in [('T23','O23'),('N23','T23'),('N23','O23')]:
                    delta=draws[left]-draws[right];lo,hi=np.nanquantile(delta,[.025,.975],axis=0)
                    rr=dict(protocol=protocol,month=month,horizon=h,driver=group,role=role,scale=scale,left=left,right=right)
                    for j,name in enumerate(NAMES):rr.update({name:pts[left][name]-pts[right][name],name+'_lo':lo[j],name+'_hi':hi[j]})
                    paired.append(rr)
    return rows,paired

def grade(d,legacy=False):
    d=d.sort_values('month');x=np.where(d.n>=1000,d.ic,np.nan);ok=np.isfinite(x);n=int(ok.sum())
    idx=np.array([pd.Period(m,'M').ordinal for m in d.month]);mu=np.nanmean(x) if n else np.nan
    sd=np.nanstd(x,ddof=1) if n>=2 else np.nan;within=np.mean(abs(x[ok]-mu)<=.05) if n else np.nan
    jumps=np.where(np.diff(idx)==1,abs(np.diff(x)),np.nan);jump=np.nanmax(jumps) if np.isfinite(jumps).any() else np.nan
    slope=np.polyfit(idx[ok]-idx[ok].min(),x[ok],1)[0] if n>=2 else np.nan
    label='insufficient' if n<2 else ('steady' if sd<=.04 and within>=.8 and (not np.isfinite(jump) or jump<=.10) else ('moderate' if sd<=.08 else 'volatile'))
    if legacy and jump>.15:label='volatile'
    return dict(n_months=n,mean=mu,std=sd,within_tolerance=within,max_adjacent_change=jump,slope=slope,drift=abs(slope*n)>.05,grade=label)
