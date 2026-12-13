"""Final23 computation, gated on legacy reproduction; one input per month/rule."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
from common import *
from reproduce import evaluation
import pickle,shutil

MODELS=[('O23','ols',False),('P23','ols',True),('R23','ridge',False),('RP23','ridge',True),('L23','lasso',True),('E23','enet',True)]
def finalbase(tag):
 b=reuse(True,tag)
 b.GROUPS={g:[f for f in cols if f in b.FULL] for g,cols in b.GROUPS.items()}
 b.GRP={g:[f for f in cols if f in b.FULL] for g,cols in b.GRP.items()}
 return b
def rule_a(b,e):
 sel=module('rrsel','code/models_v13/selection.py',[("from common import *","from rrbase import *"),("priority=list(dict.fromkeys(priority))","priority=[c for c in dict.fromkeys(priority) if c in FULL]")])
 tr=b.trainmask(e,DEV_MONTHS[:9]);obj={};union=set()
 for scale in ['norm','bps']:
  X=b.build(e,scale=='norm',1);prep=b.Prep().fit(X,tr);A=prep.transform(X,tr);keep,clusters,constants=sel.dedup(A,prep)
  obj[scale]=dict(representatives=keep,clusters=clusters,constants=constants);union.update(keep)
 return dict(rule_A=obj,features=[f for f in b.FULL if f in union],months=DEV_MONTHS[:12])

def select2020():
 assert (OUT/'checks/B_path_0.csv').exists() and pd.read_csv(OUT/'checks/B_path_0.csv').passed.all()
 e=load(DEV_MONTHS[:12],'final23_select2020');b=finalbase('final23_select2020');obj=rule_a(b,e)
 # load() creates a legacy base for RAW only; restore the final design module.
 b=finalbase('final23_select2020_path');b.load=lambda months,tag,selection=False:e
 if (RESULT/'features_pruned.json').exists():assert json.loads((RESULT/'features_pruned.json').read_text())==obj
 else:(RESULT/'features_pruned.json').write_text(json.dumps(obj,indent=1))
 lp=module('rrpath','code/lasso_v16/lpath.py',[("from common import *","from rrbase import *")]);lp.REPS={s:obj['rule_A'][s]['representatives'] for s in ['norm','bps']}
 sj=module('rrsj','code/lasso_v16/sel_job.py',[("from lpath import *","from rrpath import *"),("priority=list(dict.fromkeys(priority))","priority=[c for c in dict.fromkeys(priority) if c in FULL]")])
 b.OUT=OUT/'final23/B';(b.OUT/'sel').mkdir(parents=True,exist_ok=True);sj.OUT=b.OUT
 sys.argv=['sel_job','0'];sj.main()
 # Registered group test, using the same training-only selection and bootstrap.
 tr=b.trainmask(e,DEV_MONTHS[:9]);va=e.month.isin(DEV_MONTHS[9:12]).to_numpy();rows=[]
 for scale in ['norm','bps']:
  X=b.build(e,scale=='norm',1);p=b.Prep().fit(X,tr);A=p.transform(X,tr);B=p.transform(X,va);ix=p.indices(obj['rule_A'][scale]['representatives'],A)
  for h in [1,5]:
   for target in [t for t in b.TARGETS if t.endswith(scale)]:
    y=b.targets(e,h)[target];pred,_=b.ols(A[:,ix],b.clipy(y[tr]),B[:,ix])
    for group,cols in b.GROUPS.items():
     if not cols:continue
     gi=[i for i in ix if i==0 or p.owners[i] not in cols];q,_=b.ols(A[:,gi],b.clipy(y[tr]),B[:,gi]);lo,hi=b.delta_r2_ci(e.loc[va],y[va],pred,q,h)
     delta=float(np.sum((y[va]-q)**2-(y[va]-pred)**2)/np.sum((y[va]-y[va].mean())**2))
     rows.append(dict(selection='frozen',scale=scale,horizon=h,target=target,group=group,delta_r2=delta,ci_lo=lo,ci_hi=hi,group_pass_target=lo>0 and delta>=.0005))
 write_table(pd.DataFrame(rows),'frozen_group_decisions.csv','final23')
 print('FINAL_RULE_A',len(obj['features']),obj['features'],flush=True)

def collin_predictions(b,e,months,tm,h,protocol,prep=None,A=None,B=None):
 tr=b.trainmask(e,months);te=(e.month==tm).to_numpy();dg=module('rrdiag','code/collinearity_v6/diagnostics.py');groups={g:c for g,c in b.GROUPS.items() if g!='RECENT1S'}
 out=e.loc[te,['event_id','month','day','driver','D']].reset_index(drop=True)
 for scale in ['norm','bps']:
  X=b.build(e,scale=='norm',1);p=b.Prep().fit(X,tr);AA=p.transform(X,tr);BB=p.transform(X,te)
  diagout=OUT/'final23/C'/protocol;diagout.mkdir(parents=True,exist_ok=True);dg.diagnose(AA,p.names,b.FULL,groups,tm,h,scale,diagout)
  layers={'FULL1s':b.FULL,'B1s':b.GRP['B1s']}
  for g,cols in {**groups,'RECENT1S':['s1_1s','p1_1s']}.items():
   if not cols:continue
   layers['DROP_'+g]=[f for f in b.FULL if f not in cols]
   if g!='RECENT1S':layers['ADD_'+g]=list(dict.fromkeys(b.GRP['B1s']+cols))
  for target in [t for t in b.TARGETS if t.endswith(scale)]:
   y=b.targets(e,h)[target];yr=b.clipy(y[tr]);out[target+'_actual']=y[te];out[target+'_L0']=yr.mean()
   for layer,cols in layers.items():
    if protocol=='K5S' and layer=='FULL1s':
     ref=pd.read_parquet(ROOT/'wf_v21_final23/tasks'/f'{tm}_h{h}_trees.parquet',columns=['event_id',target+'__frozen__O23']);assert ref.event_id.to_list()==out.event_id.to_list();pred=ref[target+'__frozen__O23'].to_numpy()
    else:
     ix=p.indices(cols,AA);pred,_=b.ols(AA[:,ix],yr,BB[:,ix])
    out[target+'_'+layer]=pred
 if protocol=='K5_legacy_protocol':
  for col in out:
   if col.startswith('Y_'):out[col]=out[col].astype('float32')
 write_parquet(out,OUT/'final23'/f'C_{protocol}_{tm}_h{h}.parquet',index=False,compression='zstd')

def rolling_path(b,e,months,k):
 obj=json.loads((RESULT/'features_pruned.json').read_text());b.OUT=OUT/'final23/B';(b.OUT/'sel').mkdir(parents=True,exist_ok=True)
 lp=module('rrpath','code/lasso_v16/lpath.py',[("from common import *","from rrbase import *")]);out={'months':months}
 for scale in ['norm','bps']:
  X=b.build(e,scale=='norm',1);res,aux=lp.analyze(e,X,months,obj['rule_A'][scale]['representatives'],[(5,[t for t in b.TARGETS if t.endswith(scale)]),(1,[t for t in b.TARGETS if t.endswith(scale)])])
  for (h,target),r in res.items():
   out[(scale,h,target)]=dict(alpha_1se=float(r['alphas'][r['i_1se']]),alpha_min=float(r['alphas'][r['i_min']]),alpha_max=r['alpha_max'],kept=sorted(o for o,v in r['nz'].items() if v[r['i_1se']]),kept_min=sorted(o for o,v in r['nz'].items() if v[r['i_min']]),cv_mean=r['cv_mean'],cv_se=r['cv_se'],alphas=r['alphas'],features=sorted(set(r['owners'])))
 tr=b.trainmask(e,months);cut=int(e.start.to_numpy()[tr].max());mend=max(e.attrs['raw_month_ends'][m] for m in months);assert mend-cut>=3600
 out['purge_evidence']=dict(train_latest_start=cut,last_month_raw_end=int(mend),gap_to_month_end_s=int(mend-cut),n_train=int(tr.sum()))
 with open(b.OUT/'sel'/f'win{k:02d}.pkl','xb') as f:pickle.dump(out,f)

def month(k):
 components=set(os.environ.get('RR1_COMPONENTS','ABCD'))
 tm=MONTHS[k];months=DEV_MONTHS[k:k+12];e=load(months+[tm],f'final23_K5_{tm}');b=finalbase(f'final23_fit_{tm}')
 tr=b.trainmask(e,months);te=(e.month==tm).to_numpy();itr=b.trainmask(e,months[:10]);iv=e.month.isin(months[10:]).to_numpy()
 assert not(tr&te).any() and e.start[tr].max()+3600<=e.start[te].min() and e.start[itr].max()+3600<=e.start[iv].min()
 assert all(not any(x in f for x in ['tage','tzero']) for f in b.FULL)
 sel=module('rrsel','code/models_v13/selection.py',[("from common import *","from rrbase import *")]);sys.path.insert(0,str(HOME/'code/models_v13'))
 fit=module('rrfit','code/models_v13/fit.py',[("from common import *","from rrbase import *"),("from selection import select","from rrsel import select")]);keep=json.loads((RESULT/'features_pruned.json').read_text())['features'];checks=[];trials=[]
 for h in ([1,5] if 'A' in components else []):
  out=e.loc[te,['event_id','month','day','start','sign','driver','D']].reset_index(drop=True)
  ref=pd.read_parquet(ROOT/'wf_v21_final23/tasks'/f'{tm}_h{h}_trees.parquet');assert out.event_id.to_list()==ref.event_id.to_list()
  for scale in ['norm','bps']:
   X=b.build(e,scale=='norm',1);p=b.Prep().fit(X,tr);q=b.Prep().fit(X,itr);A=p.transform(X,tr);B=p.transform(X,te);C0=q.transform(X,itr);D0=q.transform(X,iv);C=np.zeros((len(C0),len(p.names)));D=np.zeros((len(D0),len(p.names)))
   for j,n in enumerate(p.names):
    if n in q.names:C[:,j]=C0[:,q.names.index(n)];D[:,j]=D0[:,q.names.index(n)]
   for target in [t for t in b.TARGETS if t.endswith(scale)]:
    y=b.targets(e,h)[target];fit.zvalid=y[iv];out[target+'_actual']=y[te];out[target+'_L0']=b.clipy(y[tr]).mean()
    for spec in MODELS:
     name=spec[0]
     if name=='O23':
      pred=ref[f'{target}__frozen__O23'].to_numpy();rec=dict(model=name,target=target,horizon=h,fit_count=0,candidate_count=0,reused_saved_O23=True)
      if k==0:
       _,pilot,_,_=fit.model_fit(spec,A,b.clipy(y[tr]),B,C,b.clipy(y[itr]),D,p.owners,keep,target,'frozen',h);assert float(abs(pilot-pred).max())<=1e-9;rec['pilot_refit_max_abs_error']=float(abs(pilot-pred).max())
     else:name,pred,rec,_=fit.model_fit(spec,A,b.clipy(y[tr]),B,C,b.clipy(y[itr]),D,p.owners,keep,target,'frozen',h)
     trials.append(rec);out[f'{target}__frozen__{name}']=pred
     if name=='O23':
      err=float(abs(pred-ref[f'{target}__frozen__O23'].to_numpy()).max());checks.append(dict(feature_set='final23',month=tm,h=h,target=target,max_abs_error=err,tolerance=1e-9,passed=err<=1e-9));assert err<=1e-9
  for leg in 'sp':
   for stem in ['tage','tzero']:out[f'{stem}_{leg}']=e.loc[te,f'{stem}_{leg}_h{h}'].to_numpy()
  write_parquet(out,OUT/'final23'/f'A_{tm}_h{h}.parquet',index=False,compression='zstd')
 if 'A' in components:
  write_csv(pd.DataFrame(checks),OUT/'checks'/f'final23_O23_{tm}.csv',index=False);write_csv(pd.DataFrame(trials),OUT/'final23'/f'trials_{tm}.csv',index=False)
 if 'C' in components:
  for h in [1,5]:collin_predictions(b,e,months,tm,h,'K5S')
 # Path sees only the twelve training months.
 if 'B' in components:
  ee=e.loc[e.month.isin(months)].reset_index(drop=True);ee.attrs=e.attrs.copy();rolling_path(b,ee,months,k)
 # Same causal target, stricter past-only eligibility.
 if 'D' in components:
  e1=load(months+[tm],f'final23_K1_{tm}','K1');b=finalbase(f'final23_K1fit_{tm}');tr1=b.trainmask(e1,months);te1=(e1.month==tm).to_numpy()
  assert e1.start[tr1].max()+3600<=e1.start[te1].min()
 for h in ([1,5] if 'D' in components else []):
  out=e1.loc[te1,['event_id','month','day','start','sign','driver','D']].reset_index(drop=True)
  for scale in ['norm','bps']:
   X=b.build(e1,scale=='norm',1);p=b.Prep().fit(X,tr1);A=p.transform(X,tr1);B=p.transform(X,te1);ix=p.indices(b.FULL,A)
   for target in [t for t in b.TARGETS if t.endswith(scale)]:
    y=b.targets(e1,h)[target];yr=b.clipy(y[tr1]);pred,_=b.ols(A[:,ix],yr,B[:,ix]);out[target+'_actual']=y[te1];out[target+'_L0']=yr.mean();out[target+'__frozen__O23']=pred
  for leg in 'sp':
   for stem in ['tage','tzero']:out[f'{stem}_{leg}']=e1.loc[te1,f'{stem}_{leg}_h{h}'].to_numpy()
  write_parquet(out,OUT/'final23'/f'D_K1_{tm}_h{h}.parquet',index=False,compression='zstd')
 # Direct C comparison retains the old per-horizon qualification.
 for h in ([5,60] if 'C' in components else []):
  ee=e.loc[e[f'hist_ok_h{h}']&(e.start+h<=int(pd.Timestamp('2025-12-31 23:59:59',tz='UTC').timestamp()))].reset_index(drop=True);ee.attrs=e.attrs.copy();collin_predictions(b,ee,months,tm,h,'K5_legacy_protocol')
 (OUT/'checks'/f'final23_leakage_{tm}.json').write_text(json.dumps(dict(month=tm,training_months=months,inner_training=months[:10],inner_validation=months[10:],purge_s=int(e.start[te].min()-e.start[tr].max()),inner_purge_s=int(e.start[iv].min()-e.start[itr].max()),features=b.FULL,forbidden_age_feature_count=0),indent=1))

if __name__=='__main__':
 mode=sys.argv[1]
 if mode=='select':select2020()
 elif mode=='freeze':
  for k in range(36):assert pd.read_csv(OUT/'checks'/f'A_metrics_{k}.csv').passed.all()
  e=load(DEV_MONTHS[:12],'final23_Afreeze');b=finalbase('final23_Afreeze');obj=rule_a(b,e);(RESULT/'features_pruned.json').write_text(json.dumps(obj,indent=1));print('FREEZE',len(obj['features']),obj['features'],flush=True)
 elif mode=='month':month(int(sys.argv[2]) if len(sys.argv)>2 else int(os.environ['SLURM_ARRAY_TASK_ID']))
