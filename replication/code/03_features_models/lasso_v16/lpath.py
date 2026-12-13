# Resolve all research inputs and outputs through the public configuration.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
"""Lasso path + time-series CV on standardized design (copy-based, v13 sources untouched)."""
from common import *
from sklearn.linear_model import lasso_path
from sklearn.model_selection import TimeSeriesSplit
NALPHA=80;AMIN=1e-6
PRUNED=json.loads((PRUNE/'features_pruned.json').read_text())
REPS={s:PRUNED['rule_A'][s]['representatives'] for s in ['norm','bps']}
def center(A):
 m=A.mean(0);return A-m,m
def path_fit(Z,ys,alphas):
 """Z: n x p design (no intercept col), ys standardized target. returns coefs p x na, xmean."""
 Zc,xm=center(Z);_,coefs,_=lasso_path(Zc,ys-ys.mean(),alphas=alphas,precompute=True,tol=1e-7,max_iter=10000)
 return coefs,xm
def alpha_grid(Z,ys,n=NALPHA):
 Zc,_=center(Z);amax=float(np.max(np.abs(Zc.T@(ys-ys.mean())))/len(ys));return np.logspace(np.log10(amax),np.log10(AMIN),n),amax
def pick_alphas(alphas,mean,se):
 """alpha_min: smallest mean (ties -> larger alpha); alpha_1se: largest alpha with mean<=min+SE(at min)."""
 i=min(range(len(alphas)),key=lambda j:(mean[j],-alphas[j]));thr=mean[i]+se[i];ok=[j for j in range(len(alphas)) if mean[j]<=thr]
 return i,min(ok)  # alphas decreasing -> smallest index = largest alpha
def folds_for(months):
 n=len(months);return [([months[i] for i in a],[months[i] for i in b]) for a,b in TimeSeriesSplit(n_splits=3,test_size=2).split(months)]
def owner_nonzero(coefs,owners):
 """owners: list per column -> dict owner -> bool array over alphas (any column nonzero)"""
 out={}
 for j,o in enumerate(owners):out[o]=out.get(o,np.zeros(coefs.shape[1],bool))|(coefs[j]!=0)
 return out
def run_target(e,X,months,keep,h,target,tr,cvspecs,va=None,tag=''):
 """cvspecs: list of (ctr,cva,cprep) precomputed. returns dict with alphas, coefs(main cols), owner nz, cv mean/se, etc."""
 raise NotImplementedError
def make_design(X,mask,keep):
 prep=Prep().fit(X,mask);A=prep.transform(X,mask);ix=prep.indices(keep,A)
 return prep,A,ix
def analyze(e,X,months,keep,targets_h,fold_months=None,val_mask=None,rolling_tag=''):
 """Returns per (h,target) results. months: training months (list). fold_months: months for TSS folds (default months)."""
 tr=trainmask(e,months);prep,A,ix=make_design(X,tr,keep);cols=ix[1:];owners=[prep.owners[i] for i in cols];names=[prep.names[i] for i in cols]
 folds=[]
 for cm,vm in folds_for(months):
  ctr=trainmask(e,cm);cva=e.month.isin(vm).to_numpy();assert e.start.to_numpy()[ctr].max()+3600<=e.start.to_numpy()[cva].min()
  cp=Prep().fit(X,ctr);C=cp.transform(X,ctr);D=cp.transform(X,cva);ci=cp.indices(keep,C);folds.append((ctr,cva,C[:,ci[1:]],D[:,ci[1:]],cm,vm))
 if val_mask is not None:
  VB=prep.transform(X,val_mask)[:,cols]
 res={}
 for h,tg in targets_h:
  for target in tg:
   y=targets(e,h)[target];yr=clipy(y[tr]);mu=yr.mean();sd=yr.std() or 1.;ys=(yr-mu)/sd;Z=A[:,cols]
   alphas,amax=alpha_grid(Z,ys);coefs,xm=path_fit(Z,ys,alphas)
   errs=np.zeros((len(folds),len(alphas)))
   for f,(ctr,cva,C,D,cm,vm) in enumerate(folds):
    yf=clipy(y[ctr]);m2=yf.mean();s2=yf.std() or 1.;cf,xf=path_fit(C,(yf-m2)/s2,alphas);P=(D-xf)@cf*s2+m2;errs[f]=np.mean((y[cva][:,None]-P)**2,axis=0)
   mean=errs.mean(0);se=errs.std(0,ddof=1)/np.sqrt(len(folds));i_min,i_1se=pick_alphas(alphas,mean,se)
   r=dict(alphas=alphas,alpha_max=amax,coefs=coefs,names=names,owners=owners,cv_mean=mean,cv_se=se,fold_err=errs,i_min=i_min,i_1se=i_1se,nz=owner_nonzero(coefs,owners),n_train=int(tr.sum()))
   if val_mask is not None:
    yv=y[val_mask];P=(VB-xm)@coefs*sd+mu;r['val_r2']=1-np.sum((yv[:,None]-P)**2,axis=0)/np.sum((yv-yv.mean())**2);r['n_val']=int(val_mask.sum())
   res[(h,target)]=r
 return res,dict(Z=A[:,cols],tr=tr,prep=prep,cols=cols)
