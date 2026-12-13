"""Explicit numerical definitions retained from the original estimator.

This module has no import-time data reads or output writes.
"""
import os, sys, json, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
TARGETS=['Y_cs_norm','Y_cp_norm','Y_cs_bps','Y_cp_bps','Y_diff_norm']

PERIODS={'P0':('2021-01-01','2022-07-08'),'P1':('2022-07-08','2023-03-22'),'P2':('2023-03-22','2026-01-01'),'P2a':('2023-03-22','2024-01-01'),'P2b':('2024-01-01','2025-01-01'),'P2c':('2025-01-01','2026-01-01')}

PAIRS=[('P1','P0'),('P2','P1'),('P2','P0'),('P2a','P0'),('P2b','P0'),('P2c','P0')]

REPS=9999

def mask(df,p):
    a,b=PERIODS[p];day=df.day.astype(str).to_numpy();return (day>=a)&(day<b)

def squared(a,b):return np.square(a-b).astype('float64')

def samples(a,h,rng=None):
    """Fixed-length noncircular 7 observed-day moving blocks, sequential batches."""
    if rng is None:rng=np.random.default_rng(20261202+10*h)
    n=len(a);block=min(7,n);nb=(n+block-1)//block
    for offset in range(0,REPS,128):
        size=min(128,REPS-offset)
        starts=rng.integers(0,n-block+1,size=(size,nb))
        ids=(starts[:,:,None]+np.arange(block)).reshape(size,-1)[:,:n]
        yield a[ids].sum(axis=1)

def ci(x):return np.nanquantile(x,[.025,.975])
DRIVERS=['balanced','spot_dominant','perp_dominant']

def basecells(df,cuts):
    db=np.searchsorted([.5,1,2,4],df.D.to_numpy(),side='right')
    driver=pd.Categorical(df.driver,categories=DRIVERS).codes
    assert np.all(driver>=0)
    act=np.searchsorted(cuts,df.act_common.to_numpy(),side='right')
    return db*9+driver*3+act

def part(h):
    cfg=json.loads((OUT/'composition_config.json').read_text());df=readpred('roll',h)
    cells=np.array(cfg['mapping'])[basecells(df,cfg['cuts'])];target=np.array(cfg['target']);rng=np.random.default_rng(20261202+10*h)
    cache={};rows=[]
    for p in PERIODS:
        sel=mask(df,p);sub=df.loc[sel];c=cells[sel];keep=target[c]>0;deleted=1-keep.mean();sub=sub.loc[keep];c=c[keep]
        n=len(sub);cnt=np.bincount(c,minlength=45);w=np.divide(n*target,cnt,out=np.zeros(45),where=cnt>0)[c]
        assert np.isclose(w.sum(),n,atol=1e-7)
        for t in TARGETS:
            y=sub[t+'_actual'].to_numpy();st=squared(y,sub[t+'_L0'].to_numpy())
            for l in ['B1s','FULL1s']:
                se=squared(y,sub[t+'_'+l].to_numpy());raw=1-se.sum()/st.sum();adj=1-(w*se).sum()/(w*st).sum()
                # Daily-cell counts and error sums support full re-estimation of weights in every draw.
                days,di=np.unique(sub.day.astype(str),return_inverse=True);a=np.zeros((len(days),45,3))
                np.add.at(a[:,:,0],(di,c),1);np.add.at(a[:,:,1],(di,c),se);np.add.at(a[:,:,2],(di,c),st)
                values=[]
                for b in samples(a,h,rng):
                    # samples sums only the day dimension; target composition is fixed externally.
                    assert np.all(b[:,:,0][:,target>0]>0),'bootstrap draw lacks a target-composition cell'
                    bw=np.divide(target[None,:],b[:,:,0],out=np.zeros_like(b[:,:,0]),where=b[:,:,0]>0)
                    r=1-b[:,:,1].sum(1)/b[:,:,2].sum(1);v=1-(bw*b[:,:,1]).sum(1)/(bw*b[:,:,2]).sum(1)
                    values.append(np.column_stack([r,v]))
                bs=np.concatenate(values);cache[p,t,l]=(raw,adj,bs)
                lo,hi=ci(bs[:,1]);rows.append(dict(period=p,horizon=h,target=t,layer=l,n=n,excluded_share=deleted,weight_sum=w.sum(),raw_r2=raw,adjusted_r2=adj,ci_lo=lo,ci_hi=hi,unit_weights_r2=1-np.sum(np.ones(n)*se)/np.sum(np.ones(n)*st)))
    differences=pd.read_csv(PARTS/f'period_differences_h{h}.csv')
    for new,old in PAIRS:
        for t in TARGETS:
            for l in ['B1s','FULL1s']:
                raw,adj,b=cache[new,t,l];r0,a0,b0=cache[old,t,l];rawstep=raw-r0;adjstep=adj-a0
                rawbs=b[:,0]-b0[:,0];adjbs=b[:,1]-b0[:,1];ratio=adjstep/rawstep if rawstep else np.nan
                ratio_bs=np.divide(adjbs,rawbs,out=np.full(REPS,np.nan),where=rawbs!=0);lo,hi=ci(adjbs);rlo,rhi=ci(ratio_bs)
                detected=differences.loc[(differences.comparison==new+'-'+old)&(differences.target==t)&(differences.layer==l)&(differences.metric=='r2'),'verdict'].item()=='change'
                label=('primarily relationship change' if ratio>=.7 else 'primarily composition change' if ratio<=.3 else 'both') if detected else 'not applicable'
                rows.append(dict(comparison=new+'-'+old,horizon=h,target=t,layer=l,raw_step=rawstep,adjusted_step=adjstep,step_ci_lo=lo,step_ci_hi=hi,ratio=ratio,ratio_ci_lo=rlo,ratio_ci_hi=rhi,verdict=label))
    write(rows,'composition_adjusted',h)
    print('composition complete',h,flush=True)
