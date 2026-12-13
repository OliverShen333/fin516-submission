"""RR2: immutable upstream inputs, exact legacy estimators, explicit month whitelist."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import analytic as _parity
import os, sys, json, time, importlib.util, re
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
BASE = _fin_config.REPO_DIR
RESULT=BASE/'results/2026-12-05_rerun23_lead_stability'
ROOT=Path(_fin_config.resolve('data', 'derived/signal_dataset_v1'))
WORK=ROOT/'wf_v28_rerun23_lead'
MONTHS=[f'{y}-{m:02d}' for y in range(2020,2026) for m in range(1,13)]
VAL=MONTHS[12:]
TARGETS=['Y_cs_norm','Y_cp_norm','Y_cs_bps','Y_cp_bps']
PERIODS={'P0':('2021-01-01','2022-07-08'),'P1':('2022-07-08','2023-03-22'),'P2':('2023-03-22','2026-01-01'),'P2a':('2023-03-22','2024-01-01'),'P2b':('2024-01-01','2025-01-01'),'P2c':('2025-01-01','2026-01-01')}
for p in [RESULT/'tables',RESULT/'qc',RESULT/'report',WORK/'logs',WORK/'checks',WORK/'parts',WORK/'fits']:
 p.mkdir(parents=True,exist_ok=True)
def module(name,path):
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
f23=module('rr2_f23',BASE/'code/final23_models/common.py')
mc=module('rr2_monthly',BASE/'code/monthly_v10/common.py')
rc=module('rr2_regime',BASE/'code/regime_v9/common.py')
ic=module('rr2_ic',BASE/'code/ic_v11/common.py')
f23.OUT=WORK
def savejson(p,obj):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('x') as f:json.dump(obj,f,indent=2,ensure_ascii=False,default=lambda x:x.item() if isinstance(x,np.generic) else str(x))
def csv(df,p,feature=None):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);assert not p.exists(),p
 d=pd.DataFrame(df)
 if feature is not None:d=d.assign(feature_set=feature)
 d.to_csv(p,index=False)
def pmask(df,p):
 a,b=PERIODS[p];return df.day.ge(a)&df.day.lt(b)
def init_audit():
 original=pd.read_parquet;paths=[]
 def read(path,*a,**kw):
  s=str(path);assert 'lockbox_2026' not in s and 'ext2026' not in s,s
  if str(ROOT) in s:
   dates=re.findall(r'(?<!\d)(20\d\d-\d\d)(?!\d)',Path(s).name)
   assert all(m in MONTHS for m in dates),(s,dates)
  paths.append(s)
  return original(path,*a,**kw)
 pd.read_parquet=read
 return paths
def audited_done(paths,tag,t0):
 savejson(WORK/'checks'/f'{tag}.json',dict(paths=sorted(set(paths)),wall_s=time.perf_counter()-t0,job=os.environ['SLURM_JOB_ID'],months=sorted(set(m for p in paths for m in re.findall(r'20\d\d-\d\d',Path(p).name))),feature_set='final23' if 'final' in tag else 'legacy'))
def pred(month,h,feature):
 assert month in VAL and h in [1,5]
 if feature=='legacy':p=ROOT/'wf_v9_K5S_roll/tasks'/f'{month}_h{h}_main_preds.parquet';suffix='_FULL1s'
 else:p=ROOT/'wf_v21_final23/tasks'/f'{month}_h{h}_trees.parquet';suffix='__frozen__O23'
 cols=['event_id','month','day','driver','D']+[t+s for t in TARGETS for s in ['_actual','_L0',suffix]]
 d=pd.read_parquet(p,columns=cols).rename(columns={t+suffix:t+'_FULL1s' for t in TARGETS})
 assert d.event_id.is_unique and d.month.eq(month).all() and d.day.str.startswith(month).all()
 return d
def cached(months):
 assert set(months)<=set(MONTHS)
 d=pd.concat([pd.read_parquet(ROOT/'wf_v26_supp23/cache'/f'{m}.parquet') for m in months],ignore_index=True)
 d.attrs['raw_month_ends']={m:json.loads((ROOT/'wf_v26_supp23/checks'/f'input_{m}.json').read_text())['raw_month_end'] for m in months}
 return d
def compare(new,old,keys,cols,label,tol=1e-9):
 z=new.merge(old,on=keys,suffixes=('_new','_old'),validate='one_to_one');assert len(z)==len(new)==len(old),(label,len(z),len(new),len(old))
 rows=[]
 for c in cols:
  a=pd.to_numeric(z[c+'_new'],errors='coerce').to_numpy(float);b=pd.to_numeric(z[c+'_old'],errors='coerce').to_numpy(float)
  ok=_parity.close(z[c+'_new'],z[c+'_old'],column=c,atol=tol);err=np.abs(a-b)
  rows.append(dict(check=label,column=c,cells=len(z),max_abs_diff=float(np.nanmax(err)) if np.isfinite(err).any() else 0.,passed=bool(ok.all()),tolerance=tol,feature_set='legacy'))
 csv(rows,RESULT/'qc'/f'{label}.csv')
 assert all(r['passed'] for r in rows),rows
 return rows
def samples(a,h,block):
 rng=np.random.default_rng(20261202+10*h);n=len(a);b=min(block,n);nb=(n+b-1)//b
 for k in range(0,9999,128):
  starts=rng.integers(0,n-b+1,(min(128,9999-k),nb));ix=(starts[:,:,None]+np.arange(b)).reshape(len(starts),-1)[:,:n]
  yield a[ix].sum(1)
def corr(s):
 n,x,y,xx,yy,xy=np.moveaxis(s,-1,0);den=np.maximum(n*xx-x*x,0)*np.maximum(n*yy-y*y,0)
 return np.divide(n*xy-x*y,np.sqrt(den),out=np.full(np.shape(den),np.nan),where=den>0)
def moments(y,x):
 x=x.astype(float);y=y.astype(float)
 return [np.ones(len(y)),x,y,x*x,y*y,x*y]
