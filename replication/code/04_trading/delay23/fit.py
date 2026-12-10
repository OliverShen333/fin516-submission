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
REF=ROOT/'wf_v21_final23'
EXP=[(.05,8,4),(.08,16,4),(.05,32,6),(.08,32,6),(.05,64,8),(.08,64,8)]
def params(c):return dict(learning_rate=c[0],max_leaf_nodes=c[1],max_depth=c[2],min_samples_leaf=200,l2_regularization=100,early_stopping=False,random_state=20261203)
def tune(C,v,D,z,c):
 best=np.inf;bestn=10;stale=0;calls=0;t0=time.perf_counter()
 model=CachedHistGradientBoostingRegressor(**params(c),max_iter=10,warm_start=True);vp=None;count=0
 for n in range(10,601,10):
  model.set_params(max_iter=n);model.fit(C,v);calls+=1
  if vp is None:vp=np.full((len(D),1),float(model._baseline_prediction[0,0]),order='F')
  model._predict_iterations(D,model._predictors[count:],vp,False,int(os.environ['OMP_NUM_THREADS']));count=len(model._predictors)
  loss=float(np.mean((z-vp[:,0])**2))
  if n==10:assert np.max(abs(vp[:,0]-model.predict(D)))<1e-12
  if loss<best:best=loss;bestn=n;stale=0
  else:stale+=1
  if stale>=3:break
 return dict(loss=best,best_iter=bestn,last_iter=n,fit_calls=calls,lr=c[0],leaves=c[1],depth=c[2],cap=600,hit_cap=bestn==600,seconds=time.perf_counter()-t0)
def main(k,pilot=False):
 t0=time.perf_counter();tm=MONTHS[k];months=DEV_MONTHS[k:k+12];tag=('pilot_' if pilot else '')+tm
 assert not (OUT/'timing'/f'{tag}.json').exists();assert tm not in months and tm<='2025-12'
 e=pd.concat([pd.read_parquet(OUT/'cache'/f'{m}.parquet') for m in months+[tm]],ignore_index=True)
 e.attrs['raw_month_ends']={m:json.loads((OUT/'checks'/f'build_{m}.json').read_text())['raw_end'] for m in months+[tm]}
 tr0=trainmask(e,months);te=(e.month==tm).to_numpy();it0=trainmask(e,months[:10]);iv0=e.month.isin(months[10:]).to_numpy()
 assert e.start[tr0].max()+3600<=e.start[te].min() and e.start[it0].max()+3600<=e.start[iv0].min()
 X=e[FULL];rows=[];qc=[];leaks=[];parts=[]
 for h in [1,5]:
  refpath=REF/'tasks'/f'{tm}_h{h}_trees.parquet';ref=pd.read_parquet(refpath)
  oldpath=task_file(tm,f'h{h}.parquet');old=pd.read_parquet(oldpath)
  q=e.loc[te,['event_id','month','day','start','sign','driver','D']].reset_index(drop=True);q['h']=h
  assert q.event_id.tolist()==ref.event_id.tolist()==old.event_id.tolist()
  q['g_target']=ref.Y_cs_bps_actual.to_numpy()+ref.Y_cp_bps_actual.to_numpy()
  for model in ['O23','T23']:
   q[f'x_{model}_x0']=sum(ref[f'Y_{leg}_bps__frozen__{model}'].to_numpy() for leg in ['cs','cp'])
  for model in ['M0','M6']:
   q[f'x_{model}']=sum(old[f'Y_{leg}_bps__frozen__{model}'].to_numpy() for leg in ['cs','cp'])
  for L in [0,1,2]:
   for name in ['g','no_entry','boundary']:q[f'{name}_L{L}']=e.loc[te,f'{name}_L{L}_h{h}'].to_numpy()
   available=np.isfinite(e[f'y_{L}_{h}_cs'])&np.isfinite(e[f'y_{L}_{h}_cp'])
   tr=tr0&available;itr=it0&available;iv=iv0&available
   assert not (tr&te).any() and not (itr&iv).any() and not (iv&te).any()
   p=Prep().fit(X,tr);ip=Prep().fit(X,itr);A=p.transform(X,tr);B=p.transform(X,te);C=ip.transform(X,itr);D=ip.transform(X,iv)
   ai=[j for j in range(1,A.shape[1]) if A[:,j].std()>1e-12];ci=[j for j in range(1,C.shape[1]) if C[:,j].std()>1e-12]
   leaks.append(dict(month=tm,L=L,h=h,train_months=months,inner_train_months=months[:10],inner_validation_months=months[10:],n_train_base=int(tr0.sum()),n_train=int(tr.sum()),missing_train_share=1-tr.sum()/tr0.sum(),n_inner_train=int(itr.sum()),n_inner_val=int(iv.sum()),n_test=int(te.sum()),n_test_available=int((te&available).sum()),purge_s=int(e.start[te].min()-e.start[tr].max()),inner_purge_s=int(e.start[iv].min()-e.start[itr].max()),features=FULL))
   for leg in ['cs','cp']:
    yr=e[f'y_{L}_{h}_{leg}'].to_numpy();y=clipy(yr[tr]);v=clipy(yr[itr]);mu=y.mean();sd=y.std() or 1.;cm=v.mean();cs=v.std() or 1.
    pp,beta=ols(A[:,[0]+ai],y,B[:,[0]+ai]);q[f'p_{L}_{leg}_O23']=pp
    if L==0:
     expected=ref[f'Y_{leg}_bps__frozen__O23'].to_numpy();err=float(abs(pp-expected).max())
     qc.append(dict(month=tm,h=h,leg=leg,check='O23_L0_prediction',max_abs_error=err,passed=err<1e-9))
    trials=[]
    for c in EXP:
     rec=tune(C[:,ci],(v-cm)/cs,D[:,ci],(yr[iv]-cm)/cs,c);rec.update(month=tm,L=L,h=h,leg=leg,stage='candidate');rows.append(rec);trials.append(rec)
    rec=min(trials,key=lambda z:z['loss']);model=HistGradientBoostingRegressor(**params((rec['lr'],rec['leaves'],rec['depth'])),max_iter=rec['best_iter'])
    model.fit(A[:,ai],(y-mu)/sd);pred=model.predict(B[:,ai])*sd+mu;q[f'p_{L}_{leg}_T23']=pred
    rows.append({**rec,'stage':'final'})
    if pilot and L==1 and h==5:
     naive=HistGradientBoostingRegressor(**params((rec['lr'],rec['leaves'],rec['depth'])),max_iter=rec['best_iter']);naive.fit(A[:,ai],(y-mu)/sd)
     err=float(abs(naive.predict(B[:,ai])*sd+mu-pred).max());assert err<1e-9
     qc.append(dict(month=tm,h=h,leg=leg,check='tree_independent_refit',max_abs_error=err,passed=err<1e-9))
    print('FIT',tag,L,h,leg,round(time.perf_counter()-t0,1),flush=True)
   for model in ['O23','T23']:q[f'x_{model}_L{L}']=q[f'p_{L}_cs_{model}']+q[f'p_{L}_cp_{model}']
  parts.append(q)
 dest=OUT/('pilot' if pilot else 'monthly')/f'{tm}.parquet';assert not dest.exists();pd.concat(parts,ignore_index=True).to_parquet(dest,index=False,compression='zstd')
 pd.DataFrame(rows).to_csv(OUT/'checks'/f'{tag}_trials.csv',index=False)
 write_json(OUT/'checks'/f'{tag}_fit.json',dict(checks=qc,leakage=leaks,inputs=[str(OUT/'cache'/f'{m}.parquet') for m in months+[tm]],reference_paths=[str(REF/'tasks'/f'{tm}_h{h}_trees.parquet') for h in [1,5]],old_paths=[str(task_file(tm,f'h{h}.parquet')) for h in [1,5]]))
 write_json(OUT/'timing'/f'{tag}.json',dict(month=tm,seconds=time.perf_counter()-t0,rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,pilot=pilot))
 print('DONE',tag,round(time.perf_counter()-t0,1),flush=True)
if __name__=='__main__':main(int(sys.argv[1]) if len(sys.argv)>1 else int(os.environ['SLURM_ARRAY_TASK_ID']),os.environ.get('D23_PILOT')=='1')
