# Resolve all research inputs and outputs through the public configuration.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
from common import *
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
zvalid=None
def v13_tag(m):
 p=Path(_fin_config.resolve('data', 'derived/signal_dataset_v1/wf_v13_main/checks'))/f'resolved_{m}.json'
 return json.loads(p.read_text())['tag'] if p.exists() else m
def main():
 global zvalid
 k=int(sys.argv[1]) if len(sys.argv)>1 else int(os.environ['SLURM_ARRAY_TASK_ID']);tm=MONTHS[k];tag=tm;t0=time.perf_counter();lists=json.loads((RESULT/'core_features.json').read_text())['fit_lists']
 refit_m6=k in (0,29,59)
 assert not (OUT/'timing'/f'core_{tag}.json').exists()
 months=DEV_MONTHS[k:12+k];e=load(months+[tm],'core_'+tag);tr=trainmask(e,months);te=(e.month==tm).to_numpy();itr=trainmask(e,months[:10]);iv=e.month.isin(months[10:]).to_numpy()
 assert not (tr&te).any();assert e.start[tr].max()+3600<=e.start[te].min();assert e.start[itr].max()+3600<=e.start[iv].min()
 frozen=json.loads((PRUNE/'features_pruned.json').read_text())['features'];rows=[];evid=[];recon=[]
 for h in [1,5]:
  tg=targets(e,h);pred=e.loc[te,['event_id','month','day','start','sign','driver','D']].copy().reset_index(drop=True)
  old=pd.read_parquet(Path(_fin_config.resolve('data', 'derived/signal_dataset_v1/wf_v13_main/tasks'))/f'{v13_tag(tm)}_h{h}.parquet').set_index('event_id');assert pred.event_id.to_list()==old.loc[pred.event_id].index.to_list();old=old.loc[pred.event_id]
  for scale in ['norm','bps']:
   X=build(e,scale=='norm',1);p=Prep().fit(X,tr);q=Prep().fit(X,itr);A=p.transform(X,tr);B=p.transform(X,te);C0=q.transform(X,itr);D0=q.transform(X,iv)
   C=np.zeros((len(C0),len(p.names)));D=np.zeros((len(D0),len(p.names)))
   for i,n in enumerate(p.names):
    if n in q.names:C[:,i]=C0[:,q.names.index(n)];D[:,i]=D0[:,q.names.index(n)]
   evid.append({'h':h,'scale':scale,'train_months':months,'train_latest_start':int(e.start[tr].max()),'val_earliest':int(e.start[te].min()),'purge_s':int(e.start[te].min()-e.start[tr].max()),'inner_purge_s':int(e.start[iv].min()-e.start[itr].max()),'preprocessing_months':months})
   for target in [t for t in TARGETS if t.endswith(scale)]:
    yraw=tg[target];y=clipy(yraw[tr]);v=clipy(yraw[itr]);zvalid=yraw[iv];pred[target+'_actual']=yraw[te];pred[target+'_L0']=y.mean()
    for m in ['M0','M6']:pred[f'{target}__frozen__{m}']=old[f'{target}__frozen__{m}'].to_numpy()
    specs=[(('M0','ols',False),frozen),(('C_OLS','ols',True),lists['core']),(('C_TREE','tree',True),lists['core'])]
    if lists['core_2020only']!=lists['core']:specs+=[(('D_OLS','ols',True),lists['core_2020only']),(('D_TREE','tree',True),lists['core_2020only'])]
    if refit_m6:specs.append((('M6','tree',True),frozen))
    with ThreadPoolExecutor(max_workers=2) as pool:results=list(pool.map(lambda sp:model_fit(sp[0],A,y,B,C,v,D,p.owners,sp[1],target,'core',h),specs))
    for name,ph,rec,_ in results:
     rec['month']=tm;rows.append(rec)
     if name in ('M0','M6'):
      ref=old[f'{target}__frozen__{name}'].to_numpy();recon.append({'month':tm,'h':h,'target':target,'model':name,'n':len(ph),'max_abs_diff':float(np.max(np.abs(ph-ref))),'max_rel_diff':float(np.max(np.abs(ph-ref)/np.maximum(np.abs(ref),1e-300)))})
      pred[f'{target}__refit__{name}']=ph
     else:pred[f'{target}__core__{name}']=ph
    print('FIT_TARGET',tag,h,target,'elapsed',round(time.perf_counter()-t0,1),flush=True)
  path=OUT/'tasks'/f'core_{tag}_h{h}.parquet';assert not path.exists();write_parquet(pred,path,index=False,compression='zstd')
 write_csv(pd.DataFrame(rows),OUT/'tasks'/f'core_{tag}_trials.csv',index=False);write_json(OUT/'checks'/f'core_{tag}_leakage.json',evid);write_json(OUT/'checks'/f'core_{tag}_recon.json',recon)
 write_json(OUT/'timing'/f'core_{tag}.json',{'wall_s':time.perf_counter()-t0,'fit_count':sum(r['fit_count'] for r in rows)});print('DONE',tag,round(time.perf_counter()-t0,1),flush=True)
if __name__=='__main__':main()
