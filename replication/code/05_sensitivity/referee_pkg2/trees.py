"""2026 leave-group-out refits with the explicitly authorized OOS expanded grid."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import os,sys,json,time
from pathlib import Path
import numpy as np,pandas as pd
from legacy import BASE,ROOT,WORK,RESULT,previous,eventpath,read
sys.path.insert(0,str(BASE/'code/final23_models'))
import common as c
import fit_trees as t
GROUPS={'MOMENTUM':[f'{a}{j}_1s' for a in 'sp' for j in range(1,6)],'DEV':['log_D','log_sigma0','sign'],'DRV':['q','drv_spot','drv_perp'],'FORM':['spot_push','perp_push','log_form_s'],'FUND':['fund','fund_x_sign','near30','log_to_settle']}
def main(m,scale,leg):
 assert os.environ.get('SLURM_JOB_ID')
 out=WORK/'trees'/f'{m}_{scale}_{leg}.parquet';out.parent.mkdir(parents=True,exist_ok=True)
 if out.exists():return
 start=time.perf_counter();months=previous(m)
 e=pd.concat([read(eventpath(mo),columns=c.RAW) for mo in months+[m]],ignore_index=True)
 cols=['event_id']+[f'{a}{j}_h1' for a in 'sp' for j in range(1,6)]+[f'{n}_h{h}' for h in [1,5] for n in ['ys','yp','hist_ok']]
 lag=pd.concat([read(ROOT/'lags_v4/K5'/f'{mo}.parquet',columns=cols) for mo in months+[m]],ignore_index=True)
 e=e.merge(lag,on='event_id',validate='one_to_one');ends=e.groupby('month').start.max().to_dict()
 end=pd.Timestamp('2026-11-30 23:59:59',tz='UTC').timestamp()
 e=e[e.hist_ok_h1&(e.start+5<=end)].reset_index(drop=True);e.attrs['raw_month_ends']=ends
 tr=c.trainmask(e,months);it=c.trainmask(e,months[:10]);iv=e.month.isin(months[10:]).to_numpy();te=e.month.eq(m).to_numpy()
 assert e.start[tr].max()+3600<=e.start[te].min() and e.start[it].max()+3600<=e.start[iv].min()
 X=c.build(e,scale=='norm',1);prep=c.Prep().fit(X,tr);inner=c.Prep().fit(X,it)
 A=prep.transform(X,tr);B=prep.transform(X,te);C=inner.transform(X,it);V=inner.transform(X,iv)
 target=f'Y_{leg}_{scale}';yr=c.targets(e,5)[target];y=c.clipy(yr[tr]);v=c.clipy(yr[it]);mu=y.mean();sd=y.std() or 1.;cm=v.mean();cs=v.std() or 1.
 q=e.loc[te,['event_id','month','day','driver','D']].reset_index(drop=True);q['actual']=yr[te];records=[]
 for group in ['FULL']+list(GROUPS):
  drop=[] if group=='FULL' else GROUPS[group]
  ai=[j for j in range(1,A.shape[1]) if A[:,j].std()>1e-12 and prep.owners[j] not in drop]
  ci=[j for j in range(1,C.shape[1]) if C[:,j].std()>1e-12 and inner.owners[j] not in drop]
  trials=[t.tune(C[:,ci],(v-cm)/cs,V[:,ci],(yr[iv]-cm)/cs,conf,600) for conf in t.EXP]
  r=min(trials,key=lambda z:z['loss'])
  model=t.HistGradientBoostingRegressor(**t.params((r['lr'],r['leaves'],r['depth'])),max_iter=r['best_iter'])
  model.fit(A[:,ai],(y-mu)/sd);q[group]=model.predict(B[:,ai])*sd+mu
  records.append(dict(group=group,selected=r,trials=trials,elapsed_s=time.perf_counter()-start))
  print('GROUP',m,target,group,time.perf_counter()-start,flush=True)
  if group=='FULL':
   ref=read(ROOT/'wf_v30_oos2026/A/signal'/f'{m}_h5.parquet')
   assert np.array_equal(q.event_id,ref.event_id)
   err=float(np.max(abs(q.FULL-ref[target+'__frozen__T23'])))
   assert err<=1e-9,(target,m,err)
 q.to_parquet(out,index=False)
 (out.with_suffix('.json')).write_text(json.dumps(dict(month=m,target=target,job=os.environ['SLURM_JOB_ID'],baseline_max_error=err,wall_s=time.perf_counter()-start,records=records),indent=2))
if __name__=='__main__':main(*sys.argv[1:])
