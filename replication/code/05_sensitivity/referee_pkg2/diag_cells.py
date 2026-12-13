"""Explicit numerical definitions retained from the original estimator.

This module has no import-time data reads or output writes.
"""
import os, sys, json, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from fast_bootstrap import weighted_bootstrap
def moments(y,p,q):
 return np.column_stack([np.ones(len(y)),y,y*y,p,p*p,y*p,q,q*q,y*q,(y-q)**2-(y-p)**2])

def metric(a):
 n,sy,yy,sp,pp,yp,sq,qq,yq,d=a.T;vy=yy-sy*sy/n;vp=pp-sp*sp/n;vq=qq-sq*sq/n
 with np.errstate(divide='ignore',invalid='ignore'):
  ic=np.divide(yp-sy*sp/n,np.sqrt(np.maximum(vy*vp,0)),out=np.full_like(vy,np.nan),where=(vy>0)&(vp>0));iq=np.divide(yq-sy*sq/n,np.sqrt(np.maximum(vy*vq,0)),out=np.full_like(vy,np.nan),where=(vy>0)&(vq>0));dr=np.divide(d,vy,out=np.full_like(vy,np.nan),where=vy>0)
  return np.column_stack([dr,ic-iq,ic,iq])

def cell(day,y,p,q,block):
 days,ix=np.unique(day,return_inverse=True);m=moments(y,p,q);a=np.column_stack([np.bincount(ix,weights=m[:,j],minlength=len(days)) for j in range(m.shape[1])]);point=metric(a.sum(0)[None])[0];draw=np.concatenate([metric(x) for x in weighted_bootstrap(a,5,block)]);ci=np.nanquantile(draw,[.025,.975],axis=0)
 return dict(n=len(y),days=len(days),delta_r2=point[0],delta_r2_lo=ci[0,0],delta_r2_hi=ci[1,0],delta_ic=point[1],delta_ic_lo=ci[0,1],delta_ic_hi=ci[1,1],ic_full=point[2],ic_drop=point[3],bootstrap=9999,block=block,small_sample=len(y)<1000,valid_r2_draws=int(np.isfinite(draw[:,0]).sum()),valid_ic_draws=int(np.isfinite(draw[:,1]).sum()))
