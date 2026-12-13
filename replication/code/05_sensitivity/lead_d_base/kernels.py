"""Explicit numerical definitions retained from the original estimator.

This module has no import-time data reads or output writes.
"""
import os, sys, json, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
def solve_gram(G,b):
    """Minimum-norm solution of the normal equations via a symmetric eigen decomposition (equals the lstsq minimum-norm OLS solution when the
    design has exactly collinear columns, e.g. identical missing-value indicators). Near-singular but full-rank cases (condition > 1e9) are handled by the caller with lstsq."""
    w,V=np.linalg.eigh(G);cut=1e-12*w.max();keep=w>cut;nz=w[keep]
    cond=(w.max()/nz.min()) if keep.any() else np.inf
    if cond>1e9:return None,int((~keep).sum())
    inv=np.where(keep,1./np.where(keep,w,1.),0.);return V@(inv*(V.T@b)),int((~keep).sum())
def daily(df,arrays):
 days,ix=np.unique(df.day.astype(str).to_numpy(),return_inverse=True)
 return days,np.column_stack([np.bincount(ix,weights=np.asarray(a,float),minlength=len(days)) for a in arrays])
def corr(n,sx,sy,sxx,syy,sxy):
    den=np.maximum(n*sxx-sx*sx,0)*np.maximum(n*syy-sy*sy,0)
    return np.divide(n*sxy-sx*sy,np.sqrt(den),out=np.full(np.shape(den),np.nan),where=den>0)
