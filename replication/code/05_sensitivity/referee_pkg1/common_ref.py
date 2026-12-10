"""REF1: read-only upstream imports and explicit 2020--2025 allowlist."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
from pathlib import Path
import os, sys, json, time
import numpy as np
import pandas as pd
HOME=Path(_fin_config.resolve('repo', ''))
sys.path.insert(1,str(HOME/'code/final23_models'))  # keep this package first for local finalize/figures
import common as f
from evaluate import moments, metrics
SRC=f.OUT
WORK=Path(_fin_config.resolve('data', 'derived/wf_v33_referee_pkg1'))
RES=HOME/'results/2026-12-06_referee_pkg1'
f.OUT=WORK  # common.load input audits must never touch upstream directories.
MONTHS=[f'{y}-{m:02d}' for y in range(2021,2026) for m in range(1,13)]
MODELS=['naive_D','dev_only','ret_only','dev_ret','O23','T23','ols_inter','ols_spline','ols_inter_spline']
CONT=[c for c in f.FULL if c not in ['sign','drv_spot','drv_perp','near30']]
PERIODS={'P1':('2021-01-01','2022-07-08'),'P2':('2022-07-08','2023-03-22'),'P3a':('2023-03-22','2024-01-01'),'P3b':('2024-01-01','2025-01-01'),'P3c':('2025-01-01','2026-01-01'),'ALL':('2021-01-01','2026-01-01')}
OLD_PERIOD=dict(zip(PERIODS,['P0','P1','P2a','P2b','P2c','ALL']))
def save(d,path):
    path=Path(path)
    assert not path.exists(),path
    if isinstance(d,pd.DataFrame):d.to_csv(path,index=False)
    else:path.write_text(json.dumps(d,indent=2,default=str))
def assert_job():
    assert os.environ.get('SLURM_JOB_ID'),'all calculations require Slurm'
def boot(a,seed):
    """Same noncircular daily-block draw stream as eval_mlp.boot; prefix sums."""
    n=len(a); b=min(7,n); nb=(n+b-1)//b; rem=n-(nb-1)*b
    pref=np.vstack([np.zeros((1,a.shape[1])),np.cumsum(a,axis=0)])
    full=pref[b:]-pref[:-b]; tail=pref[rem:]-pref[:-rem]
    rng=np.random.default_rng(seed)
    for k in range(0,9999,128):
        starts=rng.integers(0,n-b+1,size=(min(128,9999-k),nb))
        yield full[starts[:,:-1]].sum(1)+tail[starts[:,-1]]
def vals(s):
    n,y,yy,x,xx,xy,rx,ry,rxx,ryy,rxy,se=np.moveaxis(s,-1,0)
    from evaluate import corr
    with np.errstate(divide='ignore',invalid='ignore'):
        return np.stack([corr(n,x,y,xx,yy,xy),corr(n,rx,ry,rxx,ryy,rxy),1-se/(yy-y*y/n)],axis=-1)
def daily12(d,y,x):
    return f.daily(d,moments(y,x,np.zeros(len(y)))[:12])[1]
def mean_ci(d,v,seed=20262405):
    _,a=f.daily(d,[np.ones(len(v)),v]); bs=np.concatenate(list(boot(a,seed)))
    good=bs[:,0]>0
    return np.quantile(bs[good,1]/bs[good,0],[.025,.975]),int(good.sum())
