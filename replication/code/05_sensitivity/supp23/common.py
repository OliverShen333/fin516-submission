"""SUPP23: reuse final23 numeric routines; new outputs only."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
from pathlib import Path
import sys, json, ast, os, time
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
BASE = _fin_config.REPO_DIR
sys.path.insert(0, str(BASE/'code/final23_models'))
# Imported by filename to avoid this module's own name in sys.modules.
import importlib.util
spec=importlib.util.spec_from_file_location('final23_common',BASE/'code/final23_models/common.py')
f23=importlib.util.module_from_spec(spec);spec.loader.exec_module(f23)
from scipy.stats import rankdata
ROOT=f23.ROOT
OUT=ROOT/'wf_v26_supp23'
RESULT=BASE/'results/2026-12-05_supp23_horizon_composition'
TABLES=RESULT/'tables'
MONTHS=[f'{y}-{m:02d}' for y in range(2020,2026) for m in range(1,13)]
VAL=MONTHS[12:]
HS=[1,5,10,30,60]
END=int(pd.Timestamp('2025-12-31 23:59:59',tz='UTC').timestamp())
TARGETS=f23.TARGETS
def init():
 for p in [TABLES,RESULT/'report',OUT,OUT/'cache',OUT/'monthly',OUT/'checks',OUT/'logs',OUT/'timing',OUT/'parts']:
  p.mkdir(parents=True,exist_ok=True)
def savejson(path,obj):
 with Path(path).open('x') as f:json.dump(obj,f,indent=2,default=lambda x:x.item() if isinstance(x,np.generic) else str(x))
def savecsv(df,path):
 assert not Path(path).exists(),path
 pd.DataFrame(df).to_csv(path,index=False)
def old23(m,h):return ROOT/'wf_v21_final23/tasks'/f'{m}_h{h}_trees.parquet'
def read23(months,h):
 assert set(months)<=set(VAL)
 cols=['event_id','month','day','start','sign','driver','D']+[t+s for t in TARGETS for s in ['_actual','_L0','__frozen__O23']]
 return pd.concat([pd.read_parquet(old23(m,h),columns=cols) for m in months],ignore_index=True)
def moments(y,x,l0):
 # Matches final23 evaluate.py's metric sufficient statistics and ordering.
 rx=rankdata(x);ry=rankdata(y)
 return [np.ones(len(y)),y,y*y,x,x*x,x*y,rx,ry,rx*rx,ry*ry,rx*ry,(y-x)**2,(y-l0)**2]
def metrics(s):
 n,y,yy,x,xx,xy,rx,ry,rxx,ryy,rxy,se,st=np.moveaxis(s,-1,0)
 def corr(a,b,aa,bb,ab):
  den=np.maximum(n*aa-a*a,0)*np.maximum(n*bb-b*b,0)
  return np.divide(n*ab-a*b,np.sqrt(den),out=np.full(np.shape(den),np.nan),where=den>0)
 return np.stack([corr(x,y,xx,yy,xy),corr(rx,ry,rxx,ryy,rxy),1-se/st,1-se/(yy-y*y/n)],axis=-1)
def point(df,t):
 y=df[t+'_actual'].to_numpy(float);x=df[t+'__frozen__O23'].to_numpy(float);l0=df[t+'_L0'].to_numpy(float)
 return metrics(f23.daily(df,moments(y,x,l0))[1].sum(0))
def boot(a,h):
 rng=np.random.default_rng(20261205+10*h);n=len(a);b=min(7,n);nb=(n+b-1)//b
 for k in range(0,9999,128):
  starts=rng.integers(0,n-b+1,size=(min(128,9999-k),nb));ix=(starts[:,:,None]+np.arange(b)).reshape(len(starts),-1)[:,:n]
  yield a[ix].sum(1)
def cache(m):
 assert m in MONTHS and m<='2025-12'
 dest=OUT/'cache'/f'{m}.parquet'
 if dest.exists():return
 rawpath=ROOT/('dev' if m<'2025' else 'lockbox_2025')/f'{m}.parquet'
 lagpath=ROOT/'lags_v4/K5'/f'{m}.parquet'
 print('READ_INPUT',rawpath,lagpath,flush=True)
 e=f23.load_dev(f23.RAW,[m])
 cols=['event_id']+[f'{a}{j}_h1' for a in 'sp' for j in range(1,6)]+[f'{n}_h{h}' for h in HS for n in ['ys','yp','hist_ok','tzero_s','tzero_p']]
 lag=pd.read_parquet(lagpath,columns=cols)
 assert np.array_equal(e.event_id,lag.event_id),('same events',m)
 end=int(e.start.max());e=e.merge(lag,on='event_id',validate='one_to_one')
 elig=e.hist_ok_h1.to_numpy(bool)&(e.start.to_numpy()+5<=END)
 d=e.loc[elig].reset_index(drop=True)
 assert d.event_id.is_unique
 assert np.isfinite(d[[f'{a}{j}_h1' for a in 'sp' for j in range(1,6)]]).all().all()
 for h in HS:
  ok=d.start.to_numpy()+h<=END
  assert np.isfinite(d.loc[ok,[f'ys_h{h}',f'yp_h{h}']]).all().all(),(m,h)
  for leg in 'sp':assert (d.loc[ok&d[f'tzero_{leg}_h{h}'].to_numpy(bool),f'y{leg}_h{h}']==0).all()
 d.to_parquet(dest,index=False,compression='zstd')
 savejson(OUT/'checks'/f'input_{m}.json',dict(month=m,paths=[str(rawpath),str(lagpath)],raw_month_end=end,n_raw=len(e),n_k5s=len(d),h60_boundary_excluded=int((d.start+60>END).sum())))
def fit(k,pilot=False):
 tm=VAL[k];months=MONTHS[k:k+12];t0=time.perf_counter()
 for m in months+[tm]:cache(m)
 e=pd.concat([pd.read_parquet(OUT/'cache'/f'{m}.parquet') for m in months+[tm]],ignore_index=True)
 e.attrs['raw_month_ends']={m:json.loads((OUT/'checks'/f'input_{m}.json').read_text())['raw_month_end'] for m in months}
 tr=f23.trainmask(e,months);te=(e.month==tm).to_numpy()
 assert not (tr&te).any() and e.start[tr].max()+3600<=e.start[te].min()
 # Endpoints are the original causal h1 features for every prediction horizon.
 assert len(f23.FULL)==23 and not any(c.startswith(('tage','tzero')) for c in f23.FULL)
 prep={}
 for scale in ['norm','bps']:
  X=f23.build(e,scale=='norm',1)[f23.FULL];p=f23.Prep().fit(X,tr)
  A=p.transform(X,tr);B=p.transform(X,te);ix=[0]+[j for j in range(1,A.shape[1]) if A[:,j].std()>1e-12]
  prep[scale]=(A[:,ix],B[:,ix])
 refrows=[];inrows=[]
 for h in HS:
  assert not (OUT/'monthly'/f'{tm}_h{h}.parquet').exists()
  tg=f23.targets(e,h);out=e.loc[te,['event_id','month','day','start','sign','driver','D']].reset_index(drop=True)
  out['act_common']=.5*(np.log1p(e.loc[te,'pre_spot_quote_per_second'].to_numpy())+np.log1p(e.loc[te,'pre_perp_quote_per_second'].to_numpy()))
  ref=pd.read_parquet(old23(tm,h)) if h in [1,5] else None
  for t in TARGETS:
   A,B=prep[t.split('_')[-1]];yr=tg[t];y=f23.clipy(yr[tr]);pred,beta=f23.ols(A,y,B)
   out[t+'_actual']=yr[te];out[t+'_L0']=y.mean();out[t+'__frozen__O23']=pred
   raw=yr[tr];yin=A@beta
   inrows.append(dict(month=tm,horizon=h,target=t,r2_in=1-np.square(raw-yin).sum()/np.square(raw-raw.mean()).sum(),ic_in=np.corrcoef(raw,yin)[0,1],n_train=int(tr.sum())))
   if h in [1,5]:
    assert np.array_equal(ref.event_id,out.event_id)
    for suffix in ['__frozen__O23','_L0','_actual']:
     err=float(np.max(abs(out[t+suffix].to_numpy()-ref[t+suffix].to_numpy())))
     refrows.append(dict(month=tm,horizon=h,target=t,column=suffix,max_abs_diff=err,passed=err<1e-9))
     assert err<1e-9,refrows[-1]
  out=out.loc[out.start+60<=END].reset_index(drop=True)
  out.to_parquet(OUT/'monthly'/f'{tm}_h{h}.parquet',index=False,compression='zstd')
 savecsv(refrows,OUT/'checks'/f'refit_{tm}.csv');savecsv(inrows,OUT/'parts'/f'in_{tm}.csv')
 savejson(OUT/'timing'/f'{tm}.json',dict(month=tm,wall_s=time.perf_counter()-t0,n_test=int(te.sum()),purge_s=int(e.start[te].min()-e.start[tr].max()),preprocess_months=months,validation_month=tm,features=f23.FULL))
 print('FIT_DONE',tm,time.perf_counter()-t0,flush=True)
