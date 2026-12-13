# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
_fin_config.RESULTS_DIR.mkdir(parents=True,exist_ok=True)
from pathlib import Path
import os,sys,json,time,ast,threading
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import Lasso
sys.path.insert(0,_fin_config.resolve('legacy', 'scripts'))
from signal_io import load_dev,DEV_MONTHS
ROOT=Path(_fin_config.resolve('data', 'derived/signal_dataset_v1'))
OUT=ROOT/'wf_v21_final23'
HOME=Path(_fin_config.resolve('repo', ''))
OLD=HOME/'results/2026-12-03_models_pruning';OLDOUT=ROOT/'wf_v13_main';RESULT=HOME/'results/2026-12-05_final23_models'
_fin_sys.path.insert(0,str(_fin_package.parent))
from replication.pipeline.model_kernel import RAW, GRP, build, solve_gram
from replication.pipeline.protocol import TRAIN_WINDOW_MONTHS, PURGE_S, BLOCK_DAYS_MONTH
FULL=['log_D','log_sigma0','sign']+[f'{a}{j}_1s' for a in 'sp' for j in range(1,6)]+['q','drv_spot','drv_perp','spot_push','perp_push','log_form_s','fund','fund_x_sign','near30','log_to_settle']
GROUPS={'DEV':GRP['DEV'],'SPOT_LAGS':GRP['B1s'][:5],'PERP_LAGS':GRP['B1s'][5:],'DRV':GRP['DRV'],'FORM_REST':[c for c in GRP['FORM'] if c not in GRP['DRV']],'STATE':GRP['STATE'],'FUND':GRP['FUND'],'RECENT1S':['s1_1s','p1_1s']}
TARGETS=['Y_cs_norm','Y_cp_norm','Y_cs_bps','Y_cp_bps']
TRACE_CONTEXT=threading.local()
TRACE_LOCK=threading.Lock()
def traced_fit(model,X,y):
 directory=OUT/'fit_events';directory.mkdir(exist_ok=True);path=directory/(os.environ.get('SLURM_JOB_ID','interactive')+'.jsonl');context=getattr(TRACE_CONTEXT,'value',{});t0=time.perf_counter();record={'event':'fit_start','time':time.time(),'class':type(model).__name__,'params':model.get_params(),'context':context,'n':len(y)}
 with TRACE_LOCK,path.open('a') as f:f.write(json.dumps(record,default=str)+'\n')
 try:
  model.fit(X,y)
 except BaseException as exc:
  with TRACE_LOCK,path.open('a') as f:f.write(json.dumps({**record,'event':'fit_error','elapsed_s':time.perf_counter()-t0,'error':repr(exc)},default=str)+'\n')
  raise
 with TRACE_LOCK,path.open('a') as f:f.write(json.dumps({**record,'event':'fit_done','elapsed_s':time.perf_counter()-t0},default=str)+'\n')
 return model
MONTHS=DEV_MONTHS[TRAIN_WINDOW_MONTHS:]
PERIODS={'P0':('2021-01-01','2022-07-08'),'P1':('2022-07-08','2023-03-22'),'P2a':('2023-03-22','2024-01-01'),'P2b':('2024-01-01','2025-01-01'),'P2c':('2025-01-01','2026-01-01')}
def resolved_tag(month):
 p=OLDOUT/'checks'/f'resolved_{month}.json'
 return json.loads(p.read_text())['tag'] if p.exists() else month
def task_file(month,suffix):return OLDOUT/'tasks'/f'{resolved_tag(month)}_{suffix}'  # existing M0-M7 predictions (read-only)
def month_check(month,suffix):return OUT/'checks'/f'{resolved_tag(month)}_{suffix}'
def timing_file(month):return OUT/'timing'/f'{resolved_tag(month)}.json'
def write_json(p,obj):
 import tempfile
 path=Path(p);path.parent.mkdir(parents=True,exist_ok=True)
 fd,temporary=tempfile.mkstemp(prefix='.'+path.name+'.',suffix='.partial',dir=path.parent)
 try:
  with os.fdopen(fd,'w') as f:json.dump(obj,f,indent=1,default=lambda x:x.item() if isinstance(x,np.generic) else str(x))
  os.link(temporary,path)
 finally:
  os.unlink(temporary)
def load(months,tag,selection=False):
 assert all('2020-01'<=m<='2025-12' for m in months)
 if selection:assert max(months)<='2020-12'
 write_json(OUT/'checks'/f'inputs_{tag}.json',{'months':months,'selection_2020_only':selection,'paths':[str(ROOT/('dev' if m<'2025' else 'lockbox_2025')/(m+'.parquet')) for m in months]+[str(ROOT/'lags_v4/K5'/(m+'.parquet')) for m in months]})
 print('READ_MONTHS',tag,months,'MAX',max(months),flush=True)
 e=load_dev(RAW,months)
 cols=['event_id']+[f'{a}{j}_h1' for a in 'sp' for j in range(1,6)]+[f'{n}_h{h}' for h in [1,5] for n in ['ys','yp','hist_ok']]
 lag=pd.concat([pd.read_parquet(ROOT/'lags_v4/K5'/f'{m}.parquet',columns=cols) for m in months],ignore_index=True)
 e=e.merge(lag,on='event_id',validate='one_to_one');raw_ends=e.groupby('month').start.max().to_dict()
 eligible=e.hist_ok_h1.to_numpy(bool)&(e.start.to_numpy()+5<=int(pd.Period(os.environ.get('FIN516_TARGET_END_MONTH','2025-12'),freq='M').end_time.value//1_000_000_000))
 e=e.loc[eligible].reset_index(drop=True);e.attrs['raw_month_ends']=raw_ends
 assert e.event_id.is_unique
 assert np.isfinite(e[[f'{a}{j}_h1' for a in 'sp' for j in range(1,6)]]).all().all()
 return e
def trainmask(e,months):
 m=e.month.isin(months).to_numpy();cut=max(e.attrs.get('raw_month_ends',{}).get(month,int(e.loc[e.month==month,'start'].max())) for month in months)-PURGE_S
 return m&(e.start.to_numpy()<=cut)
def targets(e,h):
 s=e.sign.to_numpy();cs=s*e[f'ys_h{h}'].to_numpy();cp=-s*e[f'yp_h{h}'].to_numpy()
 return {'Y_cs_norm':cs/e.D.to_numpy(),'Y_cp_norm':cp/e.D.to_numpy(),'Y_cs_bps':cs,'Y_cp_bps':cp}
class Prep:
 def fit(self,X,m):
  self.par={};self.names=['intercept'];self.owners=['intercept']
  for c in FULL:
   v=X[c].to_numpy(float)[m];fin=np.isfinite(v);med=np.median(v[fin]) if fin.any() else 0.;v=np.where(fin,v,med);lo,hi=np.quantile(v,[.005,.995]);v=np.clip(v,lo,hi);mu=v.mean();sd=v.std() or 1.;flag=(~fin).any() and c!='fund_valid'
   self.par[c]=(med,lo,hi,mu,sd,flag);self.names.append(c);self.owners.append(c)
   if flag:self.names.append('miss_'+c);self.owners.append(c)
  return self
 def transform(self,X,m):
  out=[np.ones(m.sum())]
  for c,(med,lo,hi,mu,sd,flag) in self.par.items():
   v=X[c].to_numpy(float)[m];miss=~np.isfinite(v);out.append((np.clip(np.where(miss,med,v),lo,hi)-mu)/sd)
   if flag:out.append(miss.astype(float))
  return np.column_stack(out)
 def indices(self,cols,Z):return [0]+[i for i in range(1,len(self.names)) if self.owners[i] in cols and Z[:,i].std()>1e-12]
def ols(A,y,B):
 beta,_=solve_gram(A.T@A,A.T@y)
 if beta is None:beta=np.linalg.lstsq(A,y,rcond=None)[0]
 return B@beta,beta
def clipy(y):
 lo,hi=np.quantile(y,[.01,.99]);return np.clip(y,lo,hi)
def daily(df,arrays):
 days,ix=np.unique(df.day.astype(str).to_numpy(),return_inverse=True)
 return days,np.column_stack([np.bincount(ix,weights=np.asarray(a,float),minlength=len(days)) for a in arrays])
def bootstrap(a,h,block):
 rng=np.random.default_rng(20261203+10*h);n=len(a);b=min(block,n);nb=(n+b-1)//b
 for k in range(0,9999,128):
  starts=rng.integers(0,n-b+1,size=(min(128,9999-k),nb));idx=(starts[:,:,None]+np.arange(b)).reshape(len(starts),-1)[:,:n]
  yield a[idx].sum(1)
def delta_r2_ci(e,y,p,q,h,block=BLOCK_DAYS_MONTH):
 _,a=daily(e,[np.ones(len(y)),y,y*y,(y-q)**2-(y-p)**2]);v=np.concatenate([x[:,3]/(x[:,2]-x[:,1]**2/x[:,0]) for x in bootstrap(a,h,block)])
 return np.quantile(v,[.025,.975])

# Input logging happens before model fitting, including in a fresh run root.
for _directory in [OUT / n for n in ('checks','tasks','timing','selection','weights','eval','fit_events')] + [RESULT, RESULT/'tables']:
 _directory.mkdir(parents=True,exist_ok=True)

def write_parquet(frame,path,**kwargs):
 """Publish a complete parquet file exclusively, on the output filesystem."""
 import tempfile
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 fd,temporary=tempfile.mkstemp(prefix='.'+path.name+'.',suffix='.partial',dir=path.parent)
 os.close(fd)
 try:
  frame.to_parquet(temporary,**kwargs)
  os.link(temporary,path)
 finally:
  os.unlink(temporary)

def write_csv(frame,path,**kwargs):
 """Publish complete tables; sequential reduction steps may refresh a table."""
 import tempfile
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 fd,temporary=tempfile.mkstemp(prefix='.'+path.name+'.',suffix='.partial',dir=path.parent)
 os.close(fd)
 try:
  frame.to_csv(temporary,**kwargs)
  os.replace(temporary,path)
 finally:
  if os.path.exists(temporary):os.unlink(temporary)

def write_npz(path,**arrays):
 import tempfile
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 fd,temporary=tempfile.mkstemp(prefix='.'+path.name+'.',suffix='.partial',dir=path.parent)
 try:
  with os.fdopen(fd,'wb') as f:np.savez_compressed(f,**arrays)
  os.replace(temporary,path)
 finally:
  if os.path.exists(temporary):os.unlink(temporary)
