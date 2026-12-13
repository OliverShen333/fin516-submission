"""Explicit numerical definitions retained from the original estimator.

This module has no import-time data reads or output writes.
"""
import os, sys, json, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
TARGETS=['Y_cs_norm','Y_cp_norm','Y_cs_bps','Y_cp_bps']
LAYERS=['L0','B1s_own','B1s']
def verdict(lo,hi):
    return 'perpetual to spot larger' if lo>0 else 'spot to perpetual larger' if hi<0 else 'indistinguishable'

def evaluate(p,h,v,version,kind,subset):
    day,di=np.unique(p.day.to_numpy(),return_inverse=True);nd=len(day)
    assert nd>=7,(v,h,kind,subset,nd)
    daily={}
    for t in TARGETS:
        y=p[f'{t}_actual'].to_numpy()
        daily[t]={l:np.bincount(di,(y-p[f'{t}_{l}'].to_numpy())**2,minlength=nd) for l in LAYERS}
    rng=np.random.default_rng(20261202+10*h);B=9999;L=7
    starts=rng.integers(0,nd-L+1,(B,int(np.ceil(nd/L))))
    rows=[]
    for scale in ['norm','bps']:
        s=daily[f'Y_cs_{scale}'];p_=daily[f'Y_cp_{scale}']
        ds=s['L0'];dp=p_['L0'];gs=s['B1s_own']-s['B1s'];gp=p_['B1s_own']-p_['B1s']
        a=100*gs.sum()/ds.sum();b=100*gp.sum()/dp.sum()
        bs=np.empty(B);bp=np.empty(B)
        for k in range(0,B,128):
            ix=(starts[k:k+128,:,None]+np.arange(L)).reshape(-1,starts.shape[1]*L)[:,:nd]
            bs[k:k+128]=100*gs[ix].sum(1)/ds[ix].sum(1);bp[k:k+128]=100*gp[ix].sum(1)/dp[ix].sum(1)
        row=dict(version=version,variant=v,horizon=h,target_scale=scale,kind=kind,subset=subset,n=len(p),n_days=nd,inc_spot=a,inc_perp=b,diff=a-b,ratio=a/b,bootstrap_seed=20261202+10*h,mapped_from='B1s_own->B1s')
        for name,vals in [('inc_spot',bs),('inc_perp',bp),('diff',bs-bp),('ratio',bs/bp)]:row[name+'_ci_lo'],row[name+'_ci_hi']=np.quantile(vals,[.025,.975])
        row['verdict']=verdict(row['diff_ci_lo'],row['diff_ci_hi']);rows.append(row)
    return rows,{t:{l:float(x.sum()) for l,x in d.items()} for t,d in daily.items()}
