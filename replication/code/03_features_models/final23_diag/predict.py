"""Final23 monthly tree diagnostics and preregistered funding comparisons."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import analytic as _parity
from common import *
from cached_hist import CachedHistGradientBoostingRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from itertools import combinations
import resource

def select_tree_warm(A,y,B,z):
 mu=y.mean();sd=y.std() or 1.;yy=(y-mu)/sd;zz=(z-mu)/sd;trials=[]
 for lr in [.05,.08]:
  for leaves in [8,16]:
   model=CachedHistGradientBoostingRegressor(learning_rate=lr,max_leaf_nodes=leaves,max_depth=4,min_samples_leaf=200,l2_regularization=100,max_iter=10,warm_start=True,early_stopping=False,random_state=20261203)
   best=np.inf;bestn=10;stale=0
   for n in range(10,161,10):
    model.set_params(max_iter=n);model.fit(A,yy);loss=np.mean((zz-model.predict(B))**2)
    if loss<best:best=loss;bestn=n;stale=0
    else:stale+=1
    if stale>=3:break
   trials.append((best,lr,leaves,bestn))
 loss,lr,leaves,n=min(trials)
 return dict(learning_rate=lr,max_leaf_nodes=leaves,max_iter=n,max_depth=4,min_samples_leaf=200,l2_regularization=100,early_stopping=False,random_state=20261203),trials

def select_tree(A,y,B,z):
 mu=y.mean();sd=y.std() or 1.;yy=(y-mu)/sd;zz=(z-mu)/sd;trials=[]
 for lr in [.05,.08]:
  for leaves in [8,16]:
   model=HistGradientBoostingRegressor(learning_rate=lr,max_leaf_nodes=leaves,max_depth=4,min_samples_leaf=200,l2_regularization=100,max_iter=160,early_stopping=False,random_state=20261203).fit(A,yy)
   best=np.inf;bestn=10;stale=0
   for n,p in enumerate(model.staged_predict(B),1):
    if n%10:continue
    loss=np.mean((zz-p)**2)
    if loss<best:best=loss;bestn=n;stale=0
    else:stale+=1
    if stale>=3:break
   trials.append((best,lr,leaves,bestn))
 loss,lr,leaves,n=min(trials)
 return dict(learning_rate=lr,max_leaf_nodes=leaves,max_iter=n,max_depth=4,min_samples_leaf=200,l2_regularization=100,early_stopping=False,random_state=20261203),trials

def tree(A,y,B,C,v,D,z,ix):
 par,trials=select_tree(C[:,ix],v,D[:,ix],z);mu=y.mean();sd=y.std() or 1.
 model=HistGradientBoostingRegressor(**par).fit(A[:,ix],(y-mu)/sd)
 return model.predict(B[:,ix])*sd+mu,(model,ix,sd,mu),par,trials

def shape_rows(model_info,A,B,beta,names,target,month):
 model,ix,sd,mu=model_info;rng=np.random.default_rng(20261205);bg=B[rng.choice(len(B),min(256,len(B)),replace=False)];out=[]
 for f in FULL:
  j=names.index(f);tj=ix.index(j) if j in ix else None
  if tj is None:continue
  grid=np.unique(np.quantile(A[:,j],np.linspace(.01,.99,20)))
  for val in grid:
   x=bg.copy();x[:,j]=val
   out.append(dict(month=month,target=target,feature=f,kind='PDP',x=val,tree=np.mean(model.predict(x[:,ix])*sd+mu),ols=np.mean(x@beta),n=len(x)))
  edges=np.unique(np.quantile(A[:,j],np.linspace(0,1,11)));tc=[];oc=[];ns=[];cent=[]
  for k in range(len(edges)-1):
   m=(B[:,j]>=edges[k])&(B[:,j]<=edges[k+1] if k==len(edges)-2 else B[:,j]<edges[k+1]);x=B[m].copy()
   if not len(x):tc.append(0.);oc.append(0.);ns.append(0);cent.append((edges[k]+edges[k+1])/2);continue
   if len(x)>512:x=x[rng.choice(len(x),512,replace=False)]
   hi=x.copy();lo=x.copy();hi[:,j]=edges[k+1];lo[:,j]=edges[k]
   tc.append(np.mean(model.predict(hi[:,ix])-model.predict(lo[:,ix]))*sd);oc.append((edges[k+1]-edges[k])*beta[j]);ns.append(int(m.sum()));cent.append((edges[k]+edges[k+1])/2)
  tt=np.cumsum(tc)-np.array(tc)/2;oo=np.cumsum(oc)-np.array(oc)/2;weights=np.array(ns)
  if weights.sum():tt-=np.average(tt,weights=weights);oo-=np.average(oo,weights=weights)
  for x,t,o,n in zip(cent,tt,oo,ns):out.append(dict(month=month,target=target,feature=f,kind='ALE',x=x,tree=t,ols=o,n=n))
 return out

def main():
 from threadpoolctl import threadpool_limits
 thread_limiter=threadpool_limits(limits=int(os.environ.get('SLURM_CPUS_PER_TASK','1')),user_api='openmp')
 t0=time.perf_counter();k=int(sys.argv[1]) if len(sys.argv)>1 else int(os.environ['SLURM_ARRAY_TASK_ID']);smoke='--smoke' in sys.argv;tm=MONTHS[k];tag=('pilot_fast_' if smoke else 'retry1_')+tm;months=DEV_MONTHS[k:k+12]
 if not smoke and (OUT/'tasks'/f'{tm}_predictions.parquet').exists() and (OUT/'timing'/f'{tm}_predict.json').exists():
  print('SKIP_COMPLETE',tm,flush=True);return
 attempt=1
 while not smoke and (OUT/'checks'/f'inputs_predict_{tag}.json').exists() and not (OUT/'timing'/f'{tag}_predict.json').exists():
  attempt+=1;tag=f'retry{attempt}_'+tm
 if not smoke and (OUT/'timing'/f'{tag}_predict.json').exists():
  if not (OUT/'checks'/f'pred_resolved_{tm}.json').exists():write_json(OUT/'checks'/f'pred_resolved_{tm}.json',dict(tag=tag))
  print('SKIP_COMPLETE',tag,flush=True);return
 e=load(months+[tm],'predict_'+tag);tr=trainmask(e,months);te=(e.month==tm).to_numpy();itr=trainmask(e,months[:10]);iv=e.month.isin(months[10:]).to_numpy()
 assert e.start[tr].max()+3600<=e.start[te].min() and e.start[itr].max()+3600<=e.start[iv].min()
 if smoke:
  for mask,n in [(tr,4000),(itr,3000),(iv,1000),(te,700)]:mask[np.where(mask)[0][n:]]=False
 pred=e.loc[te,['event_id','day','month','start','D','sign','driver','funding_bps','to_settlement_s','formation_seconds']].copy().reset_index(drop=True)
 permrows=[];fitrows=[];shapes=[];checks=[];coefstats=[]
 for scale in ['norm','bps']:
  X=build(e,scale=='norm',1);prep=Prep().fit(X,tr);inner=Prep().fit(X,itr);A=prep.transform(X,tr);B=prep.transform(X,te);C=inner.transform(X,itr);DD=inner.transform(X,iv)
  # Each design is built only from its own training split; align by term name.
  C=np.column_stack([C[:,inner.names.index(n)] if n in inner.names else np.zeros(len(C)) for n in prep.names]);DD=np.column_stack([DD[:,inner.names.index(n)] if n in inner.names else np.zeros(len(DD)) for n in prep.names]);owners=prep.owners
  active=[i for i in range(1,A.shape[1]) if A[:,i].std()>1e-12]
  thr=np.nanquantile(abs(e.funding_bps.to_numpy()[tr]),.9);pred['high_fund']=abs(pred.funding_bps)>=thr;pred['near30']=pred.to_settlement_s<=1800
  fq=np.nanquantile((e.funding_bps*e.sign).to_numpy()[tr],[1/3,2/3]);pred['fund_tertile']=np.searchsorted(fq,(pred.funding_bps*pred.sign).to_numpy(),side='right')
  for h in [5,1]:
   tg=targets(e,h);cs=tg['Y_cs_'+scale];cp=tg['Y_cp_'+scale];tg.update({'Y_diff_'+scale:cs-cp,'Y_sum_'+scale:cs+cp})
   for target,raw in tg.items():
    if not target.endswith(scale):continue
    y=clipy(raw[tr]);z=raw[te];p,beta=ols(A,y,B);keep=[i for i,o in enumerate(owners) if o not in GROUPS['FUND']];pdrop,_=ols(A[:,keep],y,B[:,keep]);prefix=f'h{h}_{target}'
    pred[prefix+'_actual']=z;pred[prefix+'_OLS']=p;pred[prefix+'_OLS_noFUND']=pdrop
    if h==5:
     # Coefficient sufficient statistics for full models in conditional training samples.
     train=e.loc[tr];near=(train.to_settlement_s<=1800).to_numpy();high=abs(train.funding_bps.to_numpy())>=thr
     for label,mask in [('ALL',np.ones(len(A),bool)),('near30',near),('high_fund',high),('intersection',near&high)]:
      if mask.sum()<A.shape[1]+2:continue
      aa=A[mask];yy=clipy(raw[tr][mask]);dd=train.day.astype(str).to_numpy()[mask];days=np.unique(dd);gs=[];bs=[]
      for day in days:
       m=dd==day;gs.append(aa[m].T@aa[m]);bs.append(aa[m].T@yy[m])
      file=OUT/'tasks'/f'{tag}_{target}_{label}_fundcoef.npz';np.savez_compressed(file,G=np.array(gs),B=np.array(bs),days=days.astype('U10'),fund_index=prep.names.index('fund_x_sign'),names=np.array(prep.names),n=mask.sum())
     if target.startswith(('Y_cs_','Y_cp_')):
      v=clipy(raw[itr]);zvalid=raw[iv];baseinfo=None
      for group in ['FULL']+list(GROUPS):
       ix=[j for j in active if group=='FULL' or owners[j] not in GROUPS[group]]
       pp,info,par,trials=tree(A,y,B,C,v,DD,zvalid,ix);pred[prefix+'_TREE'+('' if group=='FULL' else '_no'+group)]=pp
       fitrows.append(dict(month=tm,target=target,group=group,params=json.dumps(par),trials=json.dumps(trials),n_train=len(A),n_test=len(B)))
       if group=='FULL':
        baseinfo=info;base=pp.copy();mod,idx,sd,mu=info;rng=np.random.default_rng(20261205);BB=B[:,idx]
        import joblib
        joblib.dump(dict(model=mod,ix=idx,sd=sd,mu=mu,names=prep.names,beta=beta,background=B[np.random.default_rng(20).choice(len(B),min(128,len(B)),replace=False)],grid=np.quantile(A,np.linspace(.01,.99,10),axis=0)),OUT/'tasks'/f'{tag}_{target}_tree.joblib',compress=3)
        for kind,units in [('feature',{f:[f] for f in FULL}),('joint_group',GROUPS)]:
         for unit,cols in units.items():
          js=[j for j,i in enumerate(idx) if owners[i] in cols]
          for repeat in range(5):
           order=rng.permutation(len(BB));bb=BB.copy();bb[:,js]=BB[order][:,js];pv=mod.predict(bb)*sd+mu
           delta=np.mean((z-pv)**2-(z-base)**2)/np.var(z);dic=np.corrcoef(z,base)[0,1]-np.corrcoef(z,pv)[0,1]
           permrows.append(dict(month=tm,target=target,kind=kind,unit=unit,repeat=repeat,delta_r2=delta,delta_ic=dic,n=len(z),sst=np.sum((z-z.mean())**2)))
           if k==0 and target=='Y_cs_norm' and kind=='feature' and unit=='q' and repeat==0:
            manual=np.array([row.copy() for row in BB]);manual[:,js]=BB[order][:,js];ref=mod.predict(manual)*sd+mu
            checks.append(dict(check='manual_permutation_q',target=target,max_abs_error=float(abs(ref-pv).max()),passed=bool(_parity.matches(ref,pv))))
        if k in [0,59]:
         replica=HistGradientBoostingRegressor(**par).fit(A[:,idx],(y-mu)/sd);ref=replica.predict(B[:,idx])*sd+mu
         checks.append(dict(check='independent_tree_refit',target=target,max_abs_error=float(abs(ref-base).max()),passed=bool(np.max(abs(ref-base))<1e-10)))
      shapes+=shape_rows(baseinfo,A,B,beta,prep.names,target,tm)
    if k==0 and h==5 and target in ['Y_cs_norm','Y_cp_bps']:
     independent=np.linalg.lstsq(A,y,rcond=None)[0];small=np.linalg.lstsq(A[:,keep],y,rcond=None)[0]
     delta=np.sum((z-pdrop)**2-(z-p)**2)/np.sum((z-z.mean())**2);reference=np.sum((z-B[:,keep]@small)**2-(z-B@independent)**2)/np.sum((z-z.mean())**2)
     checks.append(dict(check='independent_funding_delta_r2',target=target,max_abs_error=abs(delta-reference),passed=abs(delta-reference)<1e-10))
  print('SCALE_DONE',tag,scale,time.perf_counter()-t0,flush=True)
 path=OUT/'tasks'/f'{tag}_predictions.parquet';assert not path.exists();pred.to_parquet(path,index=False)
 pd.DataFrame(permrows).to_csv(OUT/'tasks'/f'{tag}_permutation.csv',index=False);pd.DataFrame(fitrows).to_csv(OUT/'tasks'/f'{tag}_tree_fits.csv',index=False);pd.DataFrame(shapes).to_csv(OUT/'tasks'/f'{tag}_shapes.csv',index=False)
 write_json(OUT/'checks'/f'{tag}_predict.json',checks);write_json(OUT/'timing'/f'{tag}_predict.json',dict(wall_s=time.perf_counter()-t0,rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,purge_s=int(e.start[te].min()-e.start[tr].max()),inner_purge_s=int(e.start[iv].min()-e.start[itr].max()),months=months,validation=tm))
 if not smoke:write_json(OUT/'checks'/f'pred_resolved_{tm}.json',dict(tag=tag))
 print('DONE',tag,time.perf_counter()-t0,flush=True)
if __name__=='__main__':main()
