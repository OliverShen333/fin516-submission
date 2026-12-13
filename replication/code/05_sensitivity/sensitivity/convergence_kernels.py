"""Explicit numerical definitions retained from the original estimator.

This module has no import-time data reads or output writes.
"""
import os, sys, json, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
COLS=['n','sum_D','sum_L','sum_F','F_pos','L_neg']
METRICS=['L_bps','F_bps','T_bps','L_ratio','F_ratio','T_ratio','F_positive_share','L_negative_share']
REPS=9999
_weights={}
def daily(d,h):
 l=d[f'L{h}'].to_numpy();f=d[f'F{h}'].to_numpy()
 return pd.DataFrame(dict(day=d.day,n=np.ones(len(d)),sum_D=d.D,sum_L=l,sum_F=f,F_pos=f>0,L_neg=l<0)).groupby('day',sort=True)[COLS].sum().reset_index()

def values(a):
 n,den,l,f,fp,ln=np.moveaxis(a,-1,0)
 with np.errstate(divide='ignore',invalid='ignore'):return np.stack([l/n,f/n,(l+f)/n,l/den,f/den,(l+f)/den,fp/n,ln/n],axis=-1)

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
