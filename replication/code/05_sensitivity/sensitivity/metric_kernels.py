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
def moments(y,x,l0):
 rx=rankdata(x);ry=rankdata(y);qs=pd.qcut(pd.Series(x),5,labels=False,duplicates='drop').to_numpy();finite=np.isfinite(qs);hi=(qs==np.nanmax(qs)) if finite.any() else np.zeros(len(x),bool);lo=(qs==np.nanmin(qs)) if finite.any() else np.zeros(len(x),bool)
 return [np.ones(len(y)),y,y*y,x,x*x,x*y,rx,ry,rx*rx,ry*ry,rx*ry,(y-x)**2,(y-l0)**2,y*hi,hi,y*lo,lo,((np.sign(x)==np.sign(y))&(y!=0)).astype(float),(y!=0).astype(float)]

def corr(n,x,y,xx,yy,xy):
 den=np.maximum(n*xx-x*x,0)*np.maximum(n*yy-y*y,0)
 return np.divide(n*xy-x*y,np.sqrt(den),out=np.full(np.shape(den),np.nan),where=den>0)

def metrics(s):
 n,y,yy,x,xx,xy,rx,ry,rxx,ryy,rxy,se,st,hy,hn,ly,ln,hit,hd=np.moveaxis(s,-1,0)
 with np.errstate(divide='ignore',invalid='ignore'):
  return np.stack([corr(n,x,y,xx,yy,xy),corr(n,rx,ry,rxx,ryy,rxy),1-se/(yy-y*y/n),1-se/st,hy/hn-ly/ln,hit/hd],axis=-1)

def role_arrays(df,role,scale,model=None,scheme='frozen'):
 spot=df.driver.to_numpy()=='spot_dominant';cs=spot if role=='leading' else ~spot
 suffix='_actual' if model is None else ('_L0' if model=='L0' else f'__{scheme}__{model}')
 return np.where(cs,df[f'Y_cs_{scale}'+suffix].to_numpy(),df[f'Y_cp_{scale}'+suffix].to_numpy()).astype(float)
