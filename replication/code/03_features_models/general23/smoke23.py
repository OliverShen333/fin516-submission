# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import numpy as np,os
from fit23 import hgb_fit,hgb_final,hpred
rng=np.random.default_rng(42);X=rng.normal(size=(1500,23)).astype(np.float32);X[::10,2]=np.nan;y=np.nan_to_num(X[:,0])+.1*rng.normal(size=1500);trials=[]
g,n,mu,sd,loss=hgb_fit(X[:1200],y[:1200],X[1200:],y[1200:],trials,dict(model='smoke'))
m=hgb_final(X[:1200],y[:1200],g,n,mu,sd,trials,dict(model='smoke'))
assert np.isfinite(hpred(m,X[1200:],mu,sd)).all()
print('SMOKE_PASS',g,n,loss,flush=True)
saved=hpred(m,X[1200:],mu,sd)
os.environ['G23_WORKERS']='1'
g,n,mu,sd,loss=hgb_fit(X[:1200],y[:1200],X[1200:],y[1200:],[],dict(model='serial'))
m=hgb_final(X[:1200],y[:1200],g,n,mu,sd,[],dict(model='serial'))
err=float(np.max(np.abs(saved-hpred(m,X[1200:],mu,sd))))
assert err<1e-12,err
print('PARALLEL_PARITY',err,flush=True)
