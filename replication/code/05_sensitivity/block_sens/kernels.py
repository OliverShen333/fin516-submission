"""Explicit numerical definitions retained from the original estimator.

This module has no import-time data reads or output writes.
"""
import os, sys, json, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
def daily(df,arrays):
 days,ix=np.unique(df.day.astype(str).to_numpy(),return_inverse=True)
 return days,np.column_stack([np.bincount(ix,weights=np.asarray(a,float),minlength=len(days)) for a in arrays])
def corr(n,sx,sy,sxx,syy,sxy):
    den=np.maximum(n*sxx-sx*sx,0)*np.maximum(n*syy-sy*sy,0)
    return np.divide(n*sxy-sx*sy,np.sqrt(den),out=np.full(np.shape(den),np.nan),where=den>0)
def samples(a,h,block,seed=None,reps=9999):
 rng=np.random.default_rng(20261202+10*h if seed is None else seed);n=len(a);b=min(block,n);nb=(n+b-1)//b
 for k in range(0,reps,128):
  starts=rng.integers(0,n-b+1,(min(128,reps-k),nb));ix=(starts[:,:,None]+np.arange(b)).reshape(len(starts),-1)[:,:n]
  yield a[ix].sum(1)
def evaluate(df,h,meta,block=7,scales=('norm','bps'),seed=None):
 levels=[];dirs=[]
 for scale in scales:
  arrays=[]
  for leg in ['cs','cp']:
   t=f'Y_{leg}_{scale}';y=df[t+'_actual'].to_numpy(float);b=df[t+'_B1s_own'].to_numpy(float);f=df[t+'_B1s'].to_numpy(float);arrays.extend([np.ones(len(y)),y,y*y,b,b*b,b*y,f,f*f,f*y])
  _,a=daily(df,arrays)
  def values(s):
   outputs=[]
   for j in [0,9]:
    n,y,yy,b,bb,by,f,ff,fy=np.moveaxis(s[...,j:j+9],-1,0);bc=corr(n,b,y,bb,yy,by);fc=corr(n,f,y,ff,yy,fy);outputs.extend([bc,fc,fc-bc])
   return np.stack(outputs,axis=-1)
  v=values(a.sum(0));bs=np.concatenate([values(z) for z in samples(a,h,block,seed=seed)]);ci=np.quantile(bs,[.025,.975],axis=0)
  for j,leg in [(0,'cs'),(3,'cp')]:
   target=f'Y_{leg}_{scale}';actual=df[target+'_actual'].to_numpy(float)
   for k,suffix in [(0,'_B1s_own'),(1,'_B1s')]:assert abs(v[j+k]-np.corrcoef(actual,df[target+suffix].to_numpy(float))[0,1])<1e-12
  for j,leg in [(0,'cs'),(3,'cp')]:
   row=dict(**meta,horizon=h,target_scale=scale,target=f'Y_{leg}_{scale}',n=len(df),bootstrap_seed=20261202+10*h if seed is None else seed)
   for k,col in enumerate(['base_ic','full_ic','delta_ic']):row[col]=v[j+k];row[col+'_ci_lo']=ci[0,j+k];row[col+'_ci_hi']=ci[1,j+k]
   levels.append(row)
  delta=bs[:,2]-bs[:,5];ratio=bs[:,2]/bs[:,5];dlo,dhi=np.quantile(delta,[.025,.975]);rlo,rhi=np.quantile(ratio,[.025,.975]);dirs.append(dict(**meta,horizon=h,target_scale=scale,n=len(df),delta_ic_spot=v[2],delta_ic_perp=v[5],diff=v[2]-v[5],diff_ci_lo=dlo,diff_ci_hi=dhi,ratio=v[2]/v[5],ratio_ci_lo=rlo,ratio_ci_hi=rhi,ratio_denominator_ci_contains_zero=ci[0,5]<=0<=ci[1,5],verdict='spot ΔIC larger' if dlo>0 else 'perp ΔIC larger' if dhi<0 else 'interval includes zero'))
 return levels,dirs
