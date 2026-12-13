# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
from common import *
import pickle

def evaluation(base):
 ev=module('rreval','code/models_v13/evaluate.py',[("from common import *","from rrbase import *"),("models=['M'+str(i) for i in range(8)]+(['H0','H1','H6','H7'] if h==5 else [])","models=['M'+str(i) for i in range(6)]"),("for scheme in ['frozen','rolling']:","for scheme in ['frozen']:")])
 return ev

def afit(k=0):
 b=reuse(False,f'legacyA_{k}');tm=MONTHS[k];months=DEV_MONTHS[k:k+12];e=load(months+[tm],f'A_legacy_{tm}')
 sel=module('rrsel','code/models_v13/selection.py',[("from common import *","from rrbase import *")])
 sys.path.insert(0,str(HOME/'code/models_v13'))
 fit=module('rrfit','code/models_v13/fit.py',[("from common import *","from rrbase import *"),("from selection import select","from rrsel import select")])
 tr=b.trainmask(e,months);te=(e.month==tm).to_numpy();itr=b.trainmask(e,months[:10]);iv=e.month.isin(months[10:]).to_numpy()
 assert e.start[tr].max()+3600<=e.start[te].min() and e.start[itr].max()+3600<=e.start[iv].min()
 keep=json.loads((HOME/'results/2026-12-03_models_pruning/features_pruned.json').read_text())['features'];rows=[]
 for h in [1,5]:
  ref=pd.read_parquet(b.task_file(tm,f'h{h}.parquet')) if False else pd.read_parquet(ROOT/'wf_v13_main/tasks'/f'{tm}_h{h}.parquet')
  assert e.event_id[te].to_list()==ref.event_id.to_list()
  for scale in ['norm','bps']:
   X=b.build(e,scale=='norm',1);p=b.Prep().fit(X,tr);q=b.Prep().fit(X,itr);A=p.transform(X,tr);B=p.transform(X,te);C0=q.transform(X,itr);D0=q.transform(X,iv)
   C=np.zeros((len(C0),len(p.names)));D=np.zeros((len(D0),len(p.names)))
   for i,n in enumerate(p.names):
    if n in q.names:C[:,i]=C0[:,q.names.index(n)];D[:,i]=D0[:,q.names.index(n)]
   for target in [t for t in b.TARGETS if t.endswith(scale)]:
    y=b.targets(e,h)[target];fit.zvalid=y[iv]
    for spec in [('M0','ols',False),('M1','ols',True),('M2','ridge',False),('M3','ridge',True),('M4','lasso',True),('M5','enet',True)]:
     name,pred,rec,_=fit.model_fit(spec,A,b.clipy(y[tr]),B,C,b.clipy(y[itr]),D,p.owners,keep,target,'frozen',h)
     err=float(abs(pred-ref[f'{target}__frozen__{name}'].to_numpy()).max());rows.append(dict(feature_set='legacy',check='A_refit_pilot',h=h,target=target,model=name,max_abs_error=err,tolerance=1e-9,passed=err<=1e-9))
    print('A_refit',h,target,flush=True)
 df=pd.DataFrame(rows);write_csv(df,OUT/'checks/A_refit_pilot.csv',index=False);return bool(df.passed.all())

def bpath(k=0):
 name='sel2020.pkl' if k==0 else f'win{k-1:02d}.pkl'
 b=reuse(False,f'legacyB_{k}')
 b.OUT=OUT/'legacy/B';(b.OUT/'sel').mkdir(parents=True,exist_ok=True);(b.OUT/'checks').mkdir(exist_ok=True)
 lp=module('rrpath','code/lasso_v16/lpath.py',[("from common import *","from rrbase import *")])
 sj=module('rrsj','code/lasso_v16/sel_job.py',[("from lpath import *","from rrpath import *")])
 if not (b.OUT/'sel'/name).exists():
  sys.argv=['sel_job.py',str(k)];sj.main()
 a=pickle.load(open(b.OUT/'sel'/name,'rb'));old=pickle.load(open(ROOT/'wf_v16_lasso/sel'/name,'rb'));rows=[]
 def rec(x,y,path):
  if isinstance(x,dict):
   assert set(x)==set(y),(path,set(x)^set(y))
   for key in x:rec(x[key],y[key],path+'/'+str(key))
  elif isinstance(x,np.ndarray):
   assert x.shape==y.shape
   err=float(np.nanmax(abs(x.astype(float)-y.astype(float)),initial=0.));rows.append(dict(feature_set='legacy',check='B_path',field=path,abs_error=err,tolerance=1e-9,passed=err<=1e-9))
  elif isinstance(x,(float,int,np.number)):
   err=float(abs(x-y));rows.append(dict(feature_set='legacy',check='B_path',field=path,abs_error=err,tolerance=1e-9,passed=err<=1e-9))
  else:assert x==y,(path,x,y)
 rec(a,old,name);df=pd.DataFrame(rows);write_csv(df,OUT/'checks'/f'B_path_{k}.csv',index=False);print('B_path',k,'max',df.abs_error.max(),'pass',df.passed.all(),flush=True)
 return bool(df.passed.all())

def cfit(k=0):
 sys.path.insert(0,str(HOME/'code/collinearity_v6'))
 os.environ['WF_OUT']=str(OUT/'legacy/C');os.environ['COLLIN_HORIZONS']='5,60'
 cc=module('rrcollin','code/collinearity_v6/signal_wf_v6.py');sys.argv=['wf',str(k)];cc.main();tm=MONTHS[k];rows=[]
 for h in [5,60]:
  a=pd.read_csv(cc.OUT/'tasks'/f'{tm}_h{h}_metrics.csv');o=pd.read_csv(ROOT/'wf_v6_collin_K5/tasks'/f'{tm}_h{h}_metrics.csv')
  ok=compare_frames(a,o,['rule','horizon','target','layer'],['n_train','n_test','sse','sst','oos_r2'],f'C_metrics_{tm}_{h}')
  rows.append(ok)
  for scale in ['norm','bps']:
   a=np.load(cc.OUT/'diagnostics'/f'{tm}_h{h}_{scale}.npz');o=np.load(ROOT/'wf_v6_collin_K5/diagnostics'/f'{tm}_h{h}_{scale}.npz');assert np.array_equal(a['names'],o['names'])
   for field in ['corr','vif']:
    x=a[field];y=o[field];err=np.where(np.isnan(x)&np.isnan(y),0,np.where(np.isinf(x)&(x==y),0,abs(x-y)));mx=float(err.max());rows.append(mx<=1e-9)
    write_csv(pd.DataFrame([dict(feature_set='legacy',check='C_diag',month=tm,h=h,scale=scale,field=field,abs_error=mx,tolerance=1e-9,passed=mx<=1e-9)]),OUT/'checks'/f'C_diag_{tm}_{h}_{scale}_{field}.csv',index=False)
 return all(rows)

def dfit(k=0):
 sys.path.insert(0,str(HOME/'code/missing_v4'));rows=[]
 for K in [5,1]:
  os.environ['WF_OUT']=str(OUT/f'legacy/D_K{K}');os.environ['LAGS_DIR']=f'lags_v4/K{K}'
  m=module('rrmissing','code/missing_v4/signal_wf_v4.py');m.HOR=[1,5];sys.argv=['wf',str(k)];m.main();tm=MONTHS[k]
  for h in [1,5]:
   a=pd.read_csv(m.OUT/'tasks'/f'{tm}_h{h}_metrics.csv');o=pd.read_csv(ROOT/f'wf_v4_K{K}/tasks'/f'{tm}_h{h}_metrics.csv')
   rows.append(compare_frames(a,o,['rule','horizon','target','layer'],['n_train','n_test','sse','sst','oos_r2'],f'D_metrics_K{K}_{tm}_{h}'))
 return all(rows)

def aeval(k=0,pilot=False):
 b=reuse(False,'legacyAeval');b.OUT=ROOT/'wf_v13_main'
 ev=evaluation(b);h=[1,5][k//18];period=list({**b.PERIODS,'ALL':('2021-01-01','2026-01-01')})[(k%18)//3];driver=['spot_dominant','perp_dominant','combined'][k%3]
 a,z={**b.PERIODS,'ALL':('2021-01-01','2026-01-01')}[period];months=['2021-01'] if pilot else [m for m in MONTHS if m>=a[:7] and m<=z[:7]]
 df=ev.readmonths(months,h);df=df[(df.day.astype(str)>=a)&(df.day.astype(str)<z)];df=df[df.driver.isin(['spot_dominant','perp_dominant'])] if driver=='combined' else df[df.driver==driver];rows=[]
 for role in ['leading','following']:
  for scale in ['norm','bps']:rows+=ev.evaluate_cell(df,h,period,'2021-01' if pilot else 'ALL',driver,role,scale,3 if pilot else 7)
 new=pd.DataFrame(rows)
 # A one-window pilot has a freshly evaluated month file, before the full
 # 60-window merge creates the production period tables.
 reference=(ROOT/'wf_v13_main/eval/month_2021-01.csv' if pilot else
            HOME/'results/2026-12-03_models_pruning/tables/period_metrics.csv')
 old=pd.read_csv(reference)
 keys=['horizon','period','month','driver','role','scale','scheme','model'];old=old.merge(new[keys],on=keys,validate='one_to_one')
 cols=[c for c in new if c not in keys and pd.api.types.is_numeric_dtype(new[c])]
 passed=compare_frames(new,old,keys,cols,f'A_metrics_{"pilot" if pilot else k}')
 new.insert(0,'feature_set','legacy');write_csv(new,OUT/'legacy'/f'A_metrics_{"pilot" if pilot else k}.csv',index=False);return passed

if __name__=='__main__':
 mode=sys.argv[1];k=int(sys.argv[2]) if len(sys.argv)>2 else int(os.environ.get('SLURM_ARRAY_TASK_ID',0))
 if mode in ['pilot','retry_wiring']:
  status={}
  funcs=[('A_refit',afit),('A_metrics',lambda _:aeval(2,True)),('B',bpath),('C',cfit),('D',dfit)] if mode=='pilot' else [('B',bpath),('C',cfit),('D',dfit)]
  for name,func in funcs:
   try:status[name]=dict(passed=bool(func(0)))
   except Exception as exc:
    import traceback;traceback.print_exc();status[name]=dict(passed=False,error=repr(exc))
   (OUT/'checks'/f'{mode}_status.json').write_text(json.dumps(status,indent=1));print('PILOT_STATUS',name,status[name],flush=True)
  if not all(item['passed'] for item in status.values()):raise RuntimeError('Replacement pilot failed; inspect its status receipt')
 else:
  f={'A':aeval,'B':bpath,'C':cfit,'D':dfit}[mode];assert f(k)
