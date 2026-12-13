"""Explicit numerical definitions retained from the original estimator.

This module has no import-time data reads or output writes.
"""
import os, sys, json, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from numba import njit
EPS=1e-10
@njit
def feature_engine(b,age,center=10.,scale=2.):
 n=len(b);mu=np.full(n,np.nan);s2=np.full(n,np.nan);s3=np.full(n,np.nan);eligible2=np.zeros(n,np.bool_);eligible3=np.zeros(n,np.bool_);resets=np.zeros(n,np.bool_);status=np.zeros(n,np.uint8)
 W=120;bp=np.zeros(W);bg=np.zeros(W);rp=np.zeros(W);rg=np.zeros(W);lc=2.**(-1/center);l2=2.**(-1/scale);l3=2.**(-1/3);tc=lc**W;t2=l2**W;t3=l3**W;sw=0.;sx=0.;w2=0.;v2=0.;w3=0.;v3=0.;nb=0;nr=0;first=-1
 for i in range(n):
  valid=np.isfinite(b[i])
  if age[i]>10 and first>=0:
   resets[i]=True;first=-1;bp[:]=0.;bg[:]=0.;rp[:]=0.;rg[:]=0.;sw=0.;sx=0.;w2=0.;v2=0.;w3=0.;v3=0.;nb=0;nr=0
  if sw>1e-12:mu[i]=sx/sw
  rr=np.nan
  if valid and np.isfinite(mu[i]):rr=b[i]-mu[i];rr=0. if abs(rr)<=EPS else rr
  if w2>1e-12:s2[i]=np.sqrt(max(0.,v2/w2))
  if w3>1e-12:s3[i]=np.sqrt(max(0.,v3/w3))
  base=valid and first>=0 and i-first>=60 and nb>=20 and nr>=20
  eligible2[i]=base and s2[i]>EPS;eligible3[i]=base and s3[i]>EPS
  if not valid:status[i]=0
  elif first<0 or i-first<60:status[i]=1
  elif nb<20:status[i]=2
  elif nr<20:status[i]=3
  elif not s2[i]>EPS:status[i]=4
  else:status[i]=5
  slot=i%W;oldb=bg[slot];oldr=rg[slot];newr=np.isfinite(rr);rr2=rr*rr if newr else 0.
  sx=lc*sx-tc*bp[slot]+(b[i] if valid else 0.);sw=lc*sw-tc*oldb+(1. if valid else 0.)
  v2=l2*v2-t2*rp[slot]+rr2;w2=l2*w2-t2*oldr+(1. if newr else 0.);v3=l3*v3-t3*rp[slot]+rr2;w3=l3*w3-t3*oldr+(1. if newr else 0.)
  nb=nb-int(oldb)+(1 if valid else 0);nr=nr-int(oldr)+(1 if newr else 0);bp[slot]=b[i] if valid else 0.;bg[slot]=1. if valid else 0.;rp[slot]=rr2;rg[slot]=1. if newr else 0.
  if nb==0:sw=0.;sx=0.
  if nr==0:w2=0.;v2=0.;w3=0.;v3=0.
  if valid and first<0:first=i
 return mu,s2,s3,eligible2,eligible3,resets,status

@njit
def catalogue_step(clock,b,mu,sigma,eligible,reset,spot,perp,state,trigger=4.,close=2.):
 # state: active, armed, start, mu0, sigma0, basis0, sign, spot0, perp0, first_gap.
 rows=[(0.,0.,0.,0.,0.,0.,0.,0.,0.,0.,0.,0.,0.)];rows.pop();opened=0;active_points=0;active_valid_points=0
 for i in range(len(b)):
  t=clock[i]
  if reset[i]:
   if state[0]>0:
    rows.append((state[2],float(t),state[3],state[4],state[5],state[6],state[7],state[8],state[9],2.,0.,0.,float(i)))
   state[0]=0.;state[1]=0.
  if state[0]>0:
   if not np.isfinite(b[i]):
    if state[9]<0:state[9]=float(t)
   elif state[6]*(b[i]-state[3])<=close*state[4]:
    overshoot=1. if state[6]*(b[i]-state[3])<0 else 0.;opposite=1. if state[6]*(b[i]-state[3])< -close*state[4] else 0.
    rows.append((state[2],float(t),state[3],state[4],state[5],state[6],state[7],state[8],state[9],1.,overshoot,opposite,float(i)));state[0]=0.;state[1]=1.
  if eligible[i] and state[0]==0:
   z=(b[i]-mu[i])/sigma[i]
   if abs(z)<=2:state[1]=1.
   if state[1]>0 and abs(z)>=trigger:
    state[0]=1.;state[1]=0.;state[2]=float(t);state[3]=mu[i];state[4]=sigma[i];state[5]=b[i];state[6]=1. if z>0 else -1.;state[7]=spot[i];state[8]=perp[i];state[9]=-1.;opened+=1
  if state[0]>0:
   active_points+=1
   if np.isfinite(b[i]):active_valid_points+=1
 return rows,state,opened,active_points,active_valid_points
