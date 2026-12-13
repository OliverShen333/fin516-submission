# Resolve all research inputs and outputs through the public configuration.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
from common import *
from selection import select
from sklearn.linear_model import Ridge,Lasso,ElasticNet,HuberRegressor
from sklearn.ensemble import HistGradientBoostingRegressor,GradientBoostingRegressor
from concurrent.futures import ThreadPoolExecutor
from cached_hist import CachedHistGradientBoostingRegressor
import resource
def tree_fit(A,y,B,z,params,huber=False):
 best=np.inf;bestn=10;stale=0;calls=0
 if huber:
  mod=traced_fit(GradientBoostingRegressor(loss='huber',alpha=.9,n_estimators=100,learning_rate=.05,max_depth=3,max_leaf_nodes=8,min_samples_leaf=200,max_features='sqrt',subsample=.5,random_state=20261203),A,y);calls=1
  for n,p in enumerate(mod.staged_predict(B),1):
   if n%10:continue
   r=z-p;d=1.35;loss=np.mean(np.where(abs(r)<=d,.5*r*r,d*(abs(r)-.5*d)))
   if loss<best:best=loss;bestn=n;stale=0
   else:stale+=1
   if stale>=3:break
  return best,bestn,calls
 for n in range(10,161,10):
  if n==10:mod=CachedHistGradientBoostingRegressor(**params,max_depth=4,min_samples_leaf=200,max_iter=n,warm_start=True,early_stopping=False,random_state=20261203)
  else:mod.set_params(max_iter=n)
  traced_fit(mod,A,y);calls+=1;loss=np.mean((z-mod.predict(B))**2)
  if loss<best:best=loss;bestn=n;stale=0
  else:stale+=1
  if stale>=3:break
 return best,bestn,calls
def model_fit(spec,A,y,B,C,v,D,owners,feature_cols,target,scheme,h):
 name,kind,pruned=spec;idx=[i for i,o in enumerate(owners) if i==0 or (not pruned or o in feature_cols)]
 TRACE_CONTEXT.value={'target':target,'scheme':scheme,'horizon':h,'model':name}
 # Constant columns excluded exactly as original OLS.
 idx=[i for i in idx if i==0 or A[:,i].std()>1e-12];ci=[0]+[i for i,o in enumerate(owners) if i and (not pruned or o in feature_cols) and C[:,i].std()>1e-12]
 mu=y.mean();sd=y.std() or 1.;cm=v.mean();cs=v.std() or 1.;yy=(y-mu)/sd;vv=(v-cm)/cs;calls=0;trials=[]
 if kind=='ols':
  p,beta=ols(A[:,idx],y,B[:,idx]);return name,p,{'model':name,'target':target,'scheme':scheme,'horizon':h,'fit_count':1,'candidate_count':0,'params':{},'n_features':len(idx)-1},None
 ai=[i for i in idx if i];ii=[i for i in ci if i]
 if kind in ['ridge','lasso','enet','huber']:
  if kind=='ridge':grid=[dict(alpha=a) for a in [.1,10,1000]];cls=Ridge
  if kind=='lasso':grid=[dict(alpha=a,max_iter=3000,tol=1e-5) for a in [1e-5,1e-3,.1]];cls=Lasso
  if kind=='enet':grid=[dict(alpha=a,l1_ratio=l,max_iter=3000,tol=1e-5) for a in [1e-4,.01] for l in [.25,.75]];cls=ElasticNet
  if kind=='huber':grid=[dict(alpha=a,epsilon=eps,max_iter=300,tol=1e-5) for a in [.0001,.01] for eps in [1.35,2]];cls=HuberRegressor
  for par in grid:
   m=traced_fit(cls(**par),C[:,ii],vv);calls+=1;pred=m.predict(D[:,ii])*cs+cm;r=(zvalid-pred)/cs
   loss=np.mean(np.where(abs(r)<=1.35,.5*r*r,1.35*(abs(r)-.675))) if kind=='huber' else np.mean((zvalid-pred)**2)
   trials.append((loss,par))
  loss,par=min(trials,key=lambda a:a[0]);model=traced_fit(cls(**par),A[:,ai],yy);calls+=1;p=model.predict(B[:,ai])*sd+mu;fmodel=(model,ai,sd,mu)
 else:
  ishub=kind=='huber_tree';grid=[{}] if ishub else [dict(learning_rate=.05,max_leaf_nodes=8,l2_regularization=100),dict(learning_rate=.08,max_leaf_nodes=16,l2_regularization=100)]
  for par0 in grid:
   loss,n,c=tree_fit(C[:,ii],vv,D[:,ii],(zvalid-cm)/cs,par0,ishub);calls+=c;trials.append((loss,par0,n))
  loss,par,n=min(trials,key=lambda a:a[0]);par=dict(par)
  if ishub:model=GradientBoostingRegressor(loss='huber',alpha=.9,n_estimators=n,learning_rate=.05,max_depth=3,max_leaf_nodes=8,min_samples_leaf=200,max_features='sqrt',subsample=.5,random_state=20261203)
  else:model=HistGradientBoostingRegressor(**par,max_iter=n,max_depth=4,min_samples_leaf=200,early_stopping=False,random_state=20261203)
  traced_fit(model,A[:,ai],yy);calls+=1;p=model.predict(B[:,ai])*sd+mu;par['selected_iterations']=n;fmodel=(model,ai,sd,mu)
 return name,p,{'model':name,'target':target,'scheme':scheme,'horizon':h,'fit_count':calls,'candidate_count':len(grid),'params':par,'n_features':len(ai),'internal_loss':loss},fmodel
# Per-target shared value used by threads, updated only between joined batches.
zvalid=None
def main():
 global zvalid
 k=int(sys.argv[1]) if len(sys.argv)>1 else int(os.environ['SLURM_ARRAY_TASK_ID']);pilot='--pilot' in sys.argv;tm=MONTHS[k];tag=os.environ.get('V13_TAG_PREFIX','pilot_' if pilot else '')+tm;t0=time.perf_counter()
 assert not (OUT/'timing'/f'{tag}.json').exists()
 months=DEV_MONTHS[k:12+k];e=load(months+[tm],tag);tr=trainmask(e,months);te=(e.month==tm).to_numpy();itr=trainmask(e,months[:10]);iv=e.month.isin(months[10:]).to_numpy()
 assert not (tr&te).any();assert e.start[tr].max()+3600<=e.start[te].min();assert e.start[itr].max()+3600<=e.start[iv].min()
 frozen_obj=json.loads((RESULT/'features_pruned.json').read_text());frozen=frozen_obj['features']
 if months==frozen_obj['months']:
  rolling=frozen.copy();write_json(OUT/'selection'/f'{tag}_rolling.json',{**frozen_obj,'selection':tag+'_rolling','source_selection':'frozen_same_2020_window','fit_count':0})
 else:rolling=select(e.loc[e.month.isin(months)].reset_index(drop=True),months,tag+'_rolling')['features']
 scheme_cols={'frozen':frozen,'rolling':rolling}
 rows=[];checks=[];importance=[];ablation=[];prep_evidence=[]
 for h in ([5] if pilot else [1,5]):
  tg=targets(e,h);pred=e.loc[te,['event_id','month','day','start','sign','driver','D']].copy().reset_index(drop=True)
  old_full=pd.read_parquet(ROOT/'wf_v9_K5S_roll/tasks'/f'{tm}_h{h}_main_preds.parquet').set_index('event_id');legacy_total_n=len(old_full);old=old_full.loc[pred.event_id]
  legacy_coef=pd.read_csv(ROOT/'wf_v9_K5S_roll/tasks'/f'{tm}_h{h}_coef.csv');legacy_coef=legacy_coef[legacy_coef.layer=='FULL1s']
  assert pred.event_id.to_list()==old.index.to_list()
  for scale in ['norm','bps']:
   # FULL1s features use the same 1-second lags for every prediction horizon.
   X=build(e,scale=='norm',1);p=Prep().fit(X,tr);q=Prep().fit(X,itr);A=p.transform(X,tr);B=p.transform(X,te);C0=q.transform(X,itr);D0=q.transform(X,iv)
   # Align inner design with full design; train-specific missing indicators remain training-only.
   C=np.zeros((len(C0),len(p.names)));D=np.zeros((len(D0),len(p.names)))
   for i,n in enumerate(p.names):
    if n in q.names:C[:,i]=C0[:,q.names.index(n)];D[:,i]=D0[:,q.names.index(n)]
   prep_evidence.append({'h':h,'scale':scale,'preprocessing_months':months,'preprocessing_latest':int(e.start[tr].max()),'validation_earliest':int(e.start[te].min()),'purge_s':int(e.start[te].min()-e.start[tr].max()),'inner_preprocessing_months':months[:10],'inner_purge_s':int(e.start[iv].min()-e.start[itr].max())})
   for target in [t for t in TARGETS if t.endswith(scale)]:
    yraw=tg[target];y=clipy(yraw[tr]);v=clipy(yraw[itr]);zvalid=yraw[iv];pred[target+'_actual']=yraw[te];pred[target+'_L0']=y.mean()
    assert np.isfinite(yraw[tr|te]).all()
    full_cache={};all_cache={}
    for scheme,cols in scheme_cols.items():
     specs=[('M0','ols',False),('M1','ols',True),('M2','ridge',False),('M3','ridge',True),('M4','lasso',True),('M5','enet',True),('M6','tree',True),('M7','tree',False)]
     if h==5:specs += [('H0','huber',False),('H1','huber',True),('H6','huber_tree',True),('H7','huber_tree',False)]
     reuse_all=scheme=='rolling' and cols==frozen
     runspecs=specs if scheme=='frozen' else ([] if reuse_all else [s for s in specs if s[2]])
     with ThreadPoolExecutor(max_workers=2) as pool:
      results=list(pool.map(lambda s:model_fit(s,A,y,B,C,v,D,p.owners,cols,target,scheme,h),runspecs))
     if scheme=='frozen':
      all_cache={r[0]:r for r in results}
      full_cache={r[0]:r for r in results if r[0] in ['M0','M2','M7','H0','H7']}
     else:
      for name,ph,rec,fmodel in (all_cache if reuse_all else full_cache).values():
       rec2={**rec,'scheme':scheme,'fit_count':0,'candidate_count':0,'reused_identical_feature_fit':True};results.append((name,ph,rec2,fmodel))
     for name,ph,rec,fmodel in results:
      rec['month']=tm;rows.append(rec);pred[f'{target}__{scheme}__{name}']=ph
      if name=='M0':
       legacy=old[target+'_FULL1s'].to_numpy();new=ph.astype('float32');ulp=np.abs(np.spacing(legacy));ulp=np.maximum(ulp,np.finfo('float32').smallest_subnormal);diff=np.abs(new.astype(float)-legacy.astype(float));ab=np.abs(ph-legacy.astype(float))
       lc=legacy_coef[legacy_coef.target==target];ref=B[:,[p.names.index(n) for n in lc.term]]@lc.coef.to_numpy();fd=abs(ph-ref)
       checks.append({'month':tm,'horizon':h,'target':target,'scheme':scheme,'n':len(ph),'legacy_n':legacy_total_n,'legacy_excluded_common_calendar':legacy_total_n-len(ph),'max_ulp':float(np.max(diff/ulp)),'pass':bool((diff<=ulp).all()),'max_pre_serialization_abs':float(ab.max()),'max_pre_serialization_relative':float(np.max(ab/np.maximum(abs(legacy),np.finfo(float).tiny))),'max_float64_reference_abs':float(fd.max()),'max_float64_reference_relative':float(np.max(fd/np.maximum(abs(ref),np.finfo(float).tiny)))})
      if name in ['M6','M7'] and fmodel is not None:
       if scheme=='rolling' and (name=='M7' or reuse_all):
        importance += [{**r,'scheme':'rolling'} for r in importance if r['month']==tm and r['horizon']==h and r['target']==target and r['scheme']=='frozen' and r['model']==name]
        continue
       model,idx,sd,mu=fmodel;base=np.mean((yraw[te]-ph)**2);den=np.var(yraw[te]);rng=np.random.default_rng(20261203+10*h);BB=B[:,idx]
       for g,gcols in GROUPS.items():
        js=[j for j,i in enumerate(idx) if p.owners[i] in gcols]
        for repeat in range(5):
         perm=rng.permutation(len(BB));bp=BB.copy();bp[:,js]=BB[perm][:,js];pp=model.predict(bp)*sd+mu;inc=np.mean((yraw[te]-pp)**2)-base
         importance.append(dict(month=tm,horizon=h,target=target,scheme=scheme,model=name,group=g,repeat=repeat,mse_increase=inc,r2_decrease=inc/den))
     print('FIT_TARGET',tag,h,target,scheme,'elapsed',round(time.perf_counter()-t0,1),flush=True)
     # Linear group removal comparator, entirely descriptive on validation.
     ix=p.indices(cols,A);base,_=ols(A[:,ix],y,B[:,ix])
     for g,gcols in GROUPS.items():
      j=[i for i in ix if i==0 or p.owners[i] not in gcols];pp,_=ols(A[:,j],y,B[:,j]);ablation.append(dict(month=tm,horizon=h,target=target,scheme=scheme,model='M1',group=g,r2_decrease=float((np.mean((yraw[te]-pp)**2)-np.mean((yraw[te]-base)**2))/np.var(yraw[te]))))
  path=OUT/'tasks'/f'{tag}_h{h}.parquet';assert not path.exists();write_parquet(pred,path,index=False,compression='zstd')
  print('FINISHED_H',tag,h,round(time.perf_counter()-t0,1),flush=True)
 write_csv(pd.DataFrame(rows),OUT/'tasks'/f'{tag}_trials.csv',index=False);write_csv(pd.DataFrame(importance),OUT/'tasks'/f'{tag}_importance.csv',index=False);write_csv(pd.DataFrame(ablation),OUT/'tasks'/f'{tag}_ablation.csv',index=False)
 write_json(OUT/'checks'/f'{tag}_parity.json',checks);write_json(OUT/'checks'/f'{tag}_leakage.json',prep_evidence)
 write_json(OUT/'timing'/f'{tag}.json',{'wall_s':time.perf_counter()-t0,'rss_mb':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,'fit_count':sum(r['fit_count'] for r in rows),'candidate_count':sum(r['candidate_count'] for r in rows),'rolling_features':rolling,'frozen_features':frozen,'jaccard':len(set(rolling)&set(frozen))/len(set(rolling)|set(frozen))})
 print('DONE',tag,round(time.perf_counter()-t0,1),'PARITY',all(r['pass'] for r in checks),flush=True)
if __name__=='__main__':main()
