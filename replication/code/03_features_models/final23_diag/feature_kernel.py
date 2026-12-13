"""Explicit numerical definitions retained from the original estimator.

This module has no import-time data reads or output writes.
"""
import os, sys, json, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
PARITY=True
RAW=['event_id','month','day','start','sign','driver','sigma0','D','log_D','log_sigma0','q','spot_push_bps','perp_push_bps','formation_seconds','formation_has_gap','form_spot_imbalance','form_perp_imbalance','pre_vol_bps','pre_spot_quote_per_second','pre_perp_quote_per_second','pre_spot_imbalance','pre_perp_imbalance','pre_pair_active_pct','overlaps_prior_event','same_second_reversal','same_second_reentry','funding_valid','funding_bps','to_settlement_s']

GRP={'DEV':['log_D','log_sigma0','sign'],'B':[f's{k}' for k in range(1,6)]+[f'p{k}' for k in range(1,6)],'B1s':[f's{k}_1s' for k in range(1,6)]+[f'p{k}_1s' for k in range(1,6)],
 'FORM':['q','drv_spot','drv_perp','spot_push','perp_push','log_form_s','gap','form_spot_imb','form_perp_imb'],
 'STATE':['log_pre_vol','act_common','act_ratio','pre_spot_imb','pre_perp_imb','pair_active','overlaps_prior_event','same_second_reversal','same_second_reentry'],
 'FUND':['fund','fund_x_sign','near30','log_to_settle','fund_valid'],
 'DRV':['q','drv_spot','drv_perp'],
 'ROLE':[f'ini{k}' for k in range(1,6)]+[f'fol{k}' for k in range(1,6)]}

def build(e,norm,h):
    nz=e.D.to_numpy() if norm else 1.;sg=e.sign.to_numpy();f={}
    for k in range(1,6):
        f[f's{k}']=e[f's{k}_h{h}'].to_numpy()*sg/nz;f[f'p{k}']=e[f'p{k}_h{h}'].to_numpy()*sg/nz
        f[f's{k}_1s']=e[f's{k}_h1'].to_numpy()*sg/nz;f[f'p{k}_1s']=e[f'p{k}_h1'].to_numpy()*sg/nz
    f['log_D']=e.log_D;f['log_sigma0']=e.log_sigma0;f['sign']=e.sign
    f['q']=e.q;f['drv_spot']=(e.driver=='spot_dominant').astype(float);f['drv_perp']=(e.driver=='perp_dominant').astype(float);f['spot_push']=e.spot_push_bps/nz;f['perp_push']=e.perp_push_bps/nz;f['log_form_s']=np.log1p(e.formation_seconds);f['gap']=e.formation_has_gap.astype(float);f['form_spot_imb']=e.form_spot_imbalance;f['form_perp_imb']=e.form_perp_imbalance
    sq=np.log1p(e.pre_spot_quote_per_second);pq=np.log1p(e.pre_perp_quote_per_second)
    f['log_pre_vol']=np.log1p(e.pre_vol_bps);f['act_common']=.5*(sq+pq);f['act_ratio']=pq-sq;f['pre_spot_imb']=e.pre_spot_imbalance;f['pre_perp_imb']=e.pre_perp_imbalance;f['pair_active']=e.pre_pair_active_pct
    for c in ['overlaps_prior_event','same_second_reversal','same_second_reentry']:f[c]=e[c].astype(float)
    fv=e.funding_valid.astype(bool);fb=np.where(fv,e.funding_bps,np.nan)
    f['fund']=fb;f['fund_x_sign']=fb*e.sign;f['near30']=(e.to_settlement_s<=1800).astype(float);f['log_to_settle']=np.log1p(e.to_settlement_s);f['fund_valid']=fv.astype(float)
    spotled=(e.q.to_numpy(float)>=.5)
    for k in range(1,6):
        f[f'ini{k}']=np.where(spotled,f[f's{k}_1s'],f[f'p{k}_1s']);f[f'fol{k}']=np.where(spotled,f[f'p{k}_1s'],f[f's{k}_1s'])
    if not PARITY:
        f['log_age_max_s']=np.log1p(e[f'age_max_s_h{h}'])
        f['log_age_max_p']=np.log1p(e[f'age_max_p_h{h}'])
    return pd.DataFrame(f)

def solve_gram(G,b):
    """Minimum-norm solution of the normal equations via a symmetric eigen decomposition (equals the lstsq minimum-norm OLS solution when the
    design has exactly collinear columns, e.g. identical missing-value indicators). Near-singular but full-rank cases (condition > 1e9) are handled by the caller with lstsq."""
    w,V=np.linalg.eigh(G);cut=1e-12*w.max();keep=w>cut;nz=w[keep]
    cond=(w.max()/nz.min()) if keep.any() else np.inf
    if cond>1e9:return None,int((~keep).sum())
    inv=np.where(keep,1./np.where(keep,w,1.),0.);return V@(inv*(V.T@b)),int((~keep).sum())
