"""RR1 isolated reuse of registered implementations; upstream files stay read-only."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
from pathlib import Path
import sys,types,json,os,time,hashlib
import numpy as np
import pandas as pd
HOME=Path(_fin_config.resolve('repo', ''))
CODE=HOME/'code/rerun23_models'
RESULT=HOME/'results/2026-12-05_rerun23_models_features'
ROOT=Path(_fin_config.resolve('data', 'derived/signal_dataset_v1'))
OUT=ROOT/'wf_v28_rerun23_models_features'
for p in [RESULT/'tables',RESULT/'report',OUT/'checks',OUT/'logs',OUT/'pilot',OUT/'legacy',OUT/'final23',OUT/'selection',OUT/'diagnostics',OUT/'eval']:
 p.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,_fin_config.resolve('legacy', 'scripts'))
from signal_io import load_dev,DEV_MONTHS
MONTHS=DEV_MONTHS[12:]
_RAW_CACHE={}
def module(name,rel,replacements=()):
 p=HOME/rel;s=p.read_text().replace('\nmain()\n','\n')
 for a,b in replacements:s=s.replace(a,b)
 m=types.ModuleType(name);m.__file__=str(p);sys.modules[name]=m
 exec(compile(s,str(p),'exec'),m.__dict__)
 return m
def reuse(final=False,tag='runtime'):
 rel='code/final23_models/common.py' if final else 'code/models_v13/common.py'
 m=module('rrbase',rel)
 m.RESULT=RESULT
 m.PRUNE=HOME/'results/2026-12-03_models_pruning'
 m.OUT=OUT/tag
 for d in ['checks','fit_events','tasks','timing','selection']:(m.OUT/d).mkdir(parents=True,exist_ok=True)
 return m
def manifest(tag,months,rule='K5'):
 assert months and all(m in DEV_MONTHS for m in months)
 obj=dict(months=months,rule=rule,paths=[str(ROOT/('dev' if m<'2025' else 'lockbox_2025')/(m+'.parquet')) for m in months]+[str(ROOT/'lags_v4'/rule/(m+'.parquet')) for m in months])
 (OUT/'checks'/f'inputs_{tag}.json').write_text(json.dumps(obj,indent=1))
def load(months,tag,rule='K5',legacy_h=None):
 manifest(tag,months,rule);base=reuse(False,tag)
 for month in months:
  if month not in _RAW_CACHE:_RAW_CACHE[month]=load_dev(base.RAW,[month])
 e=pd.concat([_RAW_CACHE[month] for month in months],ignore_index=True)
 cols=['event_id']+[f'{a}{j}_h1' for a in 'sp' for j in range(1,6)]+[f'{n}_h{h}' for h in [1,5,60] for n in ['ys','yp','hist_ok','tage_s','tage_p','tzero_s','tzero_p']]
 lag=pd.concat([pd.read_parquet(ROOT/'lags_v4'/rule/f'{m}.parquet',columns=cols) for m in months],ignore_index=True)
 e=e.merge(lag,on='event_id',validate='one_to_one');ends=e.groupby('month').start.max().to_dict()
 h=legacy_h or 5;eligible=e.hist_ok_h1.to_numpy(bool)&(e.start.to_numpy()+h<=int(pd.Timestamp('2025-12-31 23:59:59',tz='UTC').timestamp()))
 if legacy_h:eligible &= e[f'hist_ok_h{legacy_h}'].to_numpy(bool)
 e=e.loc[eligible].reset_index(drop=True);e.attrs['raw_month_ends']=ends
 assert e.event_id.is_unique
 return e
def write_table(df,name,feature_set):
 df=df.copy();df.insert(0,'feature_set',feature_set);df.to_csv(RESULT/'tables'/name,index=False)
def compare_frames(a,b,keys,columns,tag,tol=1e-9):
 z=a.merge(b,on=keys,suffixes=('_new','_old'),validate='one_to_one');assert len(z)==len(a)==len(b),(tag,len(a),len(b),len(z))
 rows=[]
 for col in columns:
  x=z[col+'_new'].to_numpy(float);y=z[col+'_old'].to_numpy(float)
  err=np.where(np.isnan(x)&np.isnan(y),0.,np.where(np.isinf(x)&(x==y),0.,abs(x-y)))
  for i,v in enumerate(err):rows.append(dict(feature_set='legacy',check=tag,column=col,row=i,abs_error=v,tolerance=tol,passed=bool(v<=tol)))
 if not rows:rows=[dict(feature_set='legacy',check=tag,column='key_set_match',row=0,abs_error=0.,tolerance=tol,passed=True)]
 df=pd.DataFrame(rows);df.to_csv(OUT/'checks'/f'{tag}.csv',index=False)
 print(tag,'n',len(df),'max',df.abs_error.max(),'passed',df.passed.sum(),flush=True)
 return bool(df.passed.all())
