"""Necessary RR2 OLS fits: A nested models and post-hoc leave-P0-out."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
from common import *
import resource
def afit(k,pilot=False):
 assert (WORK/'checks/A_legacy_pass.json').exists()
 m=VAL[k];months=MONTHS[k:k+12];e=cached(months+[m]);tr=f23.trainmask(e,months);te=e.month.eq(m).to_numpy();checks=[];counts=[]
 assert not (tr&te).any() and e.start[tr].max()+3600<=e.start[te].min()
 groups=['all','perp_dominant','spot_dominant'];outs={}
 for group in groups:
  gm=np.ones(len(e),bool) if group=='all' else e.driver.eq(group).to_numpy();itr=tr&gm;ite=te&gm
  assert itr.sum()>=5000
  counts.append(dict(month=m,subset=group,n_train=int(itr.sum()),n_test=int(ite.sum()),feature_set='final23'))
  preps={}
  for scale in ['norm','bps']:
   X=f23.build(e,scale=='norm',1)[f23.FULL];p=f23.Prep().fit(X,itr);A=p.transform(X,itr);B=p.transform(X,ite);preps[scale]=(p,A,B)
  for h in [1,5]:
   out=e.loc[ite,['event_id','month','day','driver','D']].reset_index(drop=True);tg=f23.targets(e,h)
   ref=pred(m,h,'final23') if group=='all' else None
   for t in TARGETS:
    p,A,B=preps[t.split('_')[-1]];y=f23.clipy(tg[t][itr]);fullix=p.indices(f23.FULL,A);opp='p' if t.startswith('Y_cs') else 's';basecols=[c for c in f23.FULL if c not in [f'{opp}{j}_1s' for j in range(1,6)]];assert len(basecols)==18
    ix=p.indices(basecols,A);full,beta=f23.ols(A[:,fullix],y,B[:,fullix]);reduced,_=f23.ols(A[:,ix],y,B[:,ix])
    if group=='all':
     assert np.array_equal(out.event_id,ref.event_id)
     for name,v in [('FULL1s',full),('actual',tg[t][ite]),('L0',np.full(ite.sum(),y.mean()))]:
      err=float(abs(v-ref[t+'_'+name].to_numpy()).max());checks.append(dict(month=m,horizon=h,target=t,column=name,max_abs_diff=err,passed=err<=1e-9,feature_set='final23'));assert err<=1e-9,checks[-1]
    if pilot:
     direct=B[:,fullix]@np.linalg.lstsq(A[:,fullix],y,rcond=None)[0];err=float(abs(full-direct).max());assert err<1e-9,(group,h,t,err)
    out[t+'_actual']=tg[t][ite].astype('float32');out[t+'_L0']=np.float32(y.mean());out[t+'_B1s_own']=reduced.astype('float32');out[t+'_B1s']=full.astype('float32')
   path=WORK/'fits'/f'{"pilot_" if pilot else ""}{m}_{group}_h{h}.parquet';assert not path.exists();out.to_parquet(path,index=False,compression='zstd')
 csv(checks,WORK/'checks'/f'A_refit_{"pilot_" if pilot else ""}{m}.csv');csv(counts,WORK/'parts'/f'A_counts_{"pilot_" if pilot else ""}{m}.csv')
 if pilot:savejson(WORK/'checks/A_pilot_pass.json',dict(passed=True,month=m,groups=3,checks=len(checks)))
def dfit(pilot=False):
 assert (WORK/'checks/D_legacy_pass.json').exists()
 if not pilot:assert (WORK/'checks/D_pilot_pass.json').exists()
 e=cached(VAL);b=int(pd.Timestamp('2022-07-08',tz='UTC').timestamp());st=e.start.to_numpy();te=st<b;tr=(st>=b)&(np.abs(st-b)>3600)
 if pilot:te &= e.month.eq('2021-01').to_numpy()
 assert not (te&tr).any() and np.abs(st[tr]-b).min()>3600 and e.month[tr].min()>='2022-07';checks=[];outs={}
 preps={}
 for scale in ['norm','bps']:
  X=f23.build(e,scale=='norm',1)[f23.FULL];p=f23.Prep().fit(X,tr);A=p.transform(X,tr);B=p.transform(X,te);ix=p.indices(f23.FULL,A);preps[scale]=(A[:,ix],B[:,ix])
 for h in [1,5]:
  tg=f23.targets(e,h);out=e.loc[te,['event_id','month','day','driver','D']].reset_index(drop=True)
  for t in TARGETS:
   A,B=preps[t.split('_')[-1]];y=f23.clipy(tg[t][tr]);x,beta=f23.ols(A,y,B)
   if pilot:
    direct=B@np.linalg.lstsq(A,y,rcond=None)[0];err=float(abs(x-direct).max());checks.append(dict(target=t,horizon=h,max_abs_diff=err,passed=err<1e-9,feature_set='final23'));assert err<1e-9,checks[-1]
   # Legacy leave-out evaluation used serialized float32 predictions.
   for name,v in [('actual',tg[t][te]),('FULL1s',x),('L0',np.full(te.sum(),y.mean()))]:out[t+'_'+name]=v.astype('float32')
  dest=WORK/'fits'/f'D_{"pilot_" if pilot else ""}P0_h{h}.parquet';assert not dest.exists();out.to_parquet(dest,index=False,compression='zstd')
 savejson(WORK/'checks'/f'D_{"pilot" if pilot else "full"}_pass.json',dict(passed=True,n_train=int(tr.sum()),n_test=int(te.sum()),train_months=sorted(e.month[tr].unique()),test_months=sorted(e.month[te].unique()),nearest_train_boundary_s=int(np.abs(st[tr]-b).min()),features=f23.FULL,post_hoc=True,lstsq=checks,rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024))
if __name__=='__main__':
 assert os.environ.get('SLURM_JOB_ID');paths=init_audit();t0=time.perf_counter();mode=sys.argv[1];k=int(os.environ.get('SLURM_ARRAY_TASK_ID','0'))
 if mode=='Apilot':afit(0,True)
 elif mode=='A':
  assert (WORK/'checks/A_pilot_pass.json').exists()
  for idx in range(2*k,min(2*k+2,60)):afit(idx)
 elif mode=='Dpilot':dfit(True)
 elif mode=='D':dfit(False)
 audited_done(paths,f'fit_final23_{mode}_{k}',t0)
