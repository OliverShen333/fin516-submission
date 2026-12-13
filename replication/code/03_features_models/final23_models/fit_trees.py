# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
from common import *
from cached_hist import CachedHistGradientBoostingRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
import resource,pickle
EXP=[(.05,8,4),(.08,16,4),(.05,32,6),(.08,32,6),(.05,64,8),(.08,64,8)]
OLDGRID=[(r,l,4) for r in [.05,.08] for l in [8,16]]
def params(c):return dict(learning_rate=c[0],max_leaf_nodes=c[1],max_depth=c[2],min_samples_leaf=200,l2_regularization=100,early_stopping=False,random_state=20261203)
def tune(C,v,D,z,c,cap):
 best=np.inf;bestn=10;stale=0;calls=0;t0=time.perf_counter()
 model=CachedHistGradientBoostingRegressor(**params(c),max_iter=10,warm_start=True);vp=None;count=0
 for n in range(10,cap+1,10):
  model.set_params(max_iter=n);model.fit(C,v);calls+=1
  if vp is None:vp=np.full((len(D),1),float(model._baseline_prediction[0,0]),order='F')
  model._predict_iterations(D,model._predictors[count:],vp,False,int(os.environ.get('OMP_NUM_THREADS',4)));count=len(model._predictors)
  loss=float(np.mean((z-vp[:,0])**2))
  if n==10:assert np.max(abs(vp[:,0]-model.predict(D)))<1e-12
  if loss<best:best=loss;bestn=n;stale=0
  else:stale+=1
  if stale>=3:break
 return dict(loss=best,best_iter=bestn,last_iter=n,fit_calls=calls,lr=c[0],leaves=c[1],depth=c[2],cap=cap,hit_cap=bestn==cap,seconds=time.perf_counter()-t0)
def main():
 k=int(sys.argv[1]);tm=MONTHS[k];tag=os.environ.get('FINAL_TAG','')+tm;t0=time.perf_counter();hs=[int(x) for x in os.environ.get('FINAL_HS','1,5').split(',')]
 assert not (OUT/'timing'/f'{tag}_trees.json').exists()
 months=DEV_MONTHS[k:12+k];e=load(months+[tm],tag+'_trees');tr=trainmask(e,months);te=(e.month==tm).to_numpy();itr=trainmask(e,months[:10]);iv=e.month.isin(months[10:]).to_numpy()
 assert not (tr&te).any() and not (itr&iv).any() and not (iv&te).any()
 assert e.start[tr].max()+3600<=e.start[te].min() and e.start[itr].max()+3600<=e.start[iv].min()
 rows=[];checks=[];leaks=[]
 for h in hs:
  tg=targets(e,h);out=e.loc[te,['event_id','month','day','start','sign','driver','D']].reset_index(drop=True)
  ref=pd.read_parquet(task_file(tm,f'h{h}.parquet'),columns=['event_id']);assert ref.event_id.to_list()==out.event_id.to_list()
  for scale in ['norm','bps']:
   X=build(e,scale=='norm',1)[FULL];p=Prep().fit(X,tr);q=Prep().fit(X,itr)
   A=p.transform(X,tr);B=p.transform(X,te);C=q.transform(X,itr);D=q.transform(X,iv)
   ai=[j for j in range(1,A.shape[1]) if A[:,j].std()>1e-12];ci=[j for j in range(1,C.shape[1]) if C[:,j].std()>1e-12]
   leaks.append(dict(month=tm,h=h,scale=scale,preprocessing_months=months,inner_preprocessing_months=months[:10],inner_validation_months=months[10:],validation_month=tm,purge_s=int(e.start[te].min()-e.start[tr].max()),inner_purge_s=int(e.start[iv].min()-e.start[itr].max()),features=FULL))
   for leg in ['cs','cp']:
    target=f'Y_{leg}_{scale}';yr=tg[target];y=clipy(yr[tr]);v=clipy(yr[itr]);mu=y.mean();sd=y.std() or 1.;cm=v.mean();cs=v.std() or 1.
    out[target+'_actual']=yr[te];out[target+'_L0']=mu
    ix=[0]+ai;pred,beta=ols(A[:,ix],y,B[:,ix]);out[target+'__frozen__O23']=pred
    if k==0:
     naive=B[:,ix]@np.linalg.lstsq(A[:,ix],y,rcond=None)[0];err=float(abs(pred-naive).max());checks.append(dict(model='O23',month=tm,h=h,target=target,max_abs_diff=err,threshold=1e-9,passed=err<1e-9))
    chosen={}
    for gridname,grid,cap in [('expanded',EXP,600),('old',OLDGRID,160)]:
     trials=[]
     for c in grid:
      rec=tune(C[:,ci],(v-cm)/cs,D[:,ci],(yr[iv]-cm)/cs,c,cap);rec.update(month=tm,horizon=h,target=target,grid=gridname);trials.append(rec);rows.append(rec)
     chosen['T23' if gridname=='expanded' else 'T23old']=min(trials,key=lambda r:r['loss'])
     if gridname=='old':chosen['T23legacy']=min([r for r in trials if (r['lr'],r['leaves']) in [(.05,8),(.08,16)]],key=lambda r:r['loss'])
    for name,rec in chosen.items():
     c=(rec['lr'],rec['leaves'],rec['depth']);model=HistGradientBoostingRegressor(**params(c),max_iter=rec['best_iter']);model.fit(A[:,ai],(y-mu)/sd);pp=model.predict(B[:,ai])*sd+mu;out[target+'__frozen__'+name]=pp
     rr={**rec,'grid':'final','model':name,'selected_upper_boundary':rec['leaves']==(64 if name=='T23' else 16) or rec['depth']==(8 if name=='T23' else 4),'learning_rate_endpoint':True};rows.append(rr)
     if k==0 and h==5 and scale=='bps' and name=='T23':
      plain=HistGradientBoostingRegressor(**params(c),max_iter=rec['best_iter']);plain.fit(A[:,ai],(y-mu)/sd);err=float(np.max(abs(plain.predict(B[:,ai])*sd+mu-pp)));checks.append(dict(model='T23',month=tm,h=h,target=target,max_abs_diff=err,threshold=1e-9,passed=err<1e-9))
      with (OUT/'weights'/f'{tag}_{target}_tree.pkl').open('xb') as f:pickle.dump(dict(model=model,Xtrain=A[:,ai],ytrain=(y-mu)/sd,B=B[:,ai],pred=pp,mu=mu,sd=sd),f)
    write_json(OUT/'checks'/f'{tag}_h{h}_{target}_tree_trials.json',[r for r in rows if r['horizon']==h and r['target']==target])
    print('TREE_TARGET',tm,h,target,round(time.perf_counter()-t0,1),flush=True)
  write_parquet(out,OUT/'tasks'/f'{tag}_h{h}_trees.parquet',index=False,compression='zstd')
 write_csv(pd.DataFrame(rows),OUT/'tasks'/f'{tag}_tree_trials.csv',index=False);write_json(OUT/'checks'/f'{tag}_tree_acceptance.json',checks);write_json(OUT/'checks'/f'{tag}_tree_leakage.json',leaks)
 write_json(OUT/'timing'/f'{tag}_trees.json',dict(wall_s=time.perf_counter()-t0,rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,month=tm,threads=int(os.environ.get('OMP_NUM_THREADS',4))))
if __name__=='__main__':main()
