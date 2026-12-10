"""Frozen linear lead estimator with incremental D controls. Numerical work: Slurm only."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import ast
import json
import os
import resource
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd

BASE=Path(_fin_config.resolve('repo', ''))
OUT=BASE/'results/2026-12-08_lead_d_base'
ROOT=Path(_fin_config.resolve('data', 'derived/signal_dataset_v1'))
MONTHS=pd.period_range('2021-01','2026-11',freq='M').astype(str).tolist()
GROUPS=['perp_dominant','spot_dominant']
PERIODS={'P1':('2021-01-01','2022-07-08'),'P2':('2022-07-08','2023-03-22'),
 'P3':('2023-03-22','2026-01-01'),'P3a':('2023-03-22','2024-01-01'),
 'P3b':('2024-01-01','2025-01-01'),'P3c':('2025-01-01','2026-01-01'),
 'ALL':('2021-01-01','2026-01-01'),'2026':('2026-01-01','2026-12-01')}
SEED=20261553
def pure(rel,names,ns):
 nodes=[n for n in ast.parse((BASE/rel).read_text()).body if isinstance(n,ast.FunctionDef) and n.name in names]
 assert len(nodes)==len(names)
 exec(compile(ast.Module(body=nodes,type_ignores=[]),rel,'exec'),ns)
ns=dict(np=np,pd=pd)
pure('code/missing_v4/signal_wf_v4.py',['solve_gram'],ns)
pure('code/final23_models/common.py',['daily'],ns)
pure('code/regime_v9/common.py',['corr'],ns)
solve,daily,corr=[ns[k] for k in ['solve_gram','daily','corr']]
def eventpath(m):return ROOT/('dev' if m<'2025' else 'lockbox_'+m[:4])/(m+'.parquet')
def lagpath(m):return ROOT/('wf_v30_oos2026/lags/K5' if m.startswith('2026') else 'lags_v4/K5')/(m+'.parquet')
def refpath(m,g):
 return (ROOT.parent/'wf_v34_referee_pkg2/lead'/g/m/'tasks' if m.startswith('2026') else ROOT/('wf_v8_perp_dom' if g=='perp_dominant' else 'wf_v8_spot_dom')/'tasks')/f'{m}_h5_main_preds.parquet'
def csv(rows,name):
 p=OUT/name
 assert not p.exists(),p
 pd.DataFrame(rows).to_csv(p,index=False,float_format='%.17g')
def homecheck():
 import subprocess
 used=int(subprocess.check_output(['du','-sx',_fin_config.resolve('user', '')],text=True).split()[0])*1024
 assert used<=9*1024**3, f'Home exceeds 9 GiB: {used}'
 return used
def fit(k):
 started=time.time();homecheck();m=MONTHS[k]
 tr=[str(pd.Period(m,'M')-i) for i in range(12,0,-1)]
 cols=['event_id','month','day','start','sign','driver','D','log_D','log_sigma0']
 lc=['event_id']+[f'{a}{i}_h1' for a in 'sp' for i in range(1,6)]+['ys_h5','yp_h5','hist_ok_h1','hist_ok_h5']
 manifest=[];frames=[]
 for mo in tr+[m]:
  ep,lp=eventpath(mo),lagpath(mo)
  e=pd.read_parquet(ep,columns=cols);l=pd.read_parquet(lp,columns=lc)
  assert e.event_id.is_unique and l.event_id.is_unique
  z=e.merge(l,on='event_id',how='left',validate='one_to_one');assert len(z)==len(e)
  frames.append(z)
  manifest.extend([dict(path=str(p),bytes=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns) for p in [ep,lp]])
 e=pd.concat(frames,ignore_index=True);del frames
 assert e.event_id.is_unique and (e.D>0).all() and e.sign.isin([-1,1]).all()
 assert np.allclose(e.log_D,np.log(e.D),rtol=0,atol=1e-12)
 train_end=e.start[e.month.isin(tr)].max()
 intr=e.month.isin(tr).to_numpy()&(e.start<=train_end-3600).to_numpy()
 inte=e.month.eq(m).to_numpy()
 end=int(pd.Period('2026-11' if m.startswith('2026') else '2025-12','M').end_time.value//10**9)
 eligible=(e.hist_ok_h1&e.hist_ok_h5).to_numpy(bool)&(e.start.to_numpy()+5<=end)
 sg=e.sign.to_numpy();names=[f'{a}{i}' for a in 'sp' for i in range(1,6)]+['log_D','log_sigma0','signed_D']
 X=np.column_stack([e[f'{a}{i}_h1'].to_numpy()*sg for a in 'sp' for i in range(1,6)]+[e.log_D,e.log_sigma0,e.D*e.sign])
 Y=np.column_stack([sg*e.ys_h5.to_numpy(),-sg*e.yp_h5.to_numpy()])
 checks=[];audits=[]
 for group in GROUPS:
  istr=intr&eligible&e.driver.eq(group).to_numpy();iste=inte&eligible&e.driver.eq(group).to_numpy()
  assert istr.sum()>=5000 and not (istr&iste).any() and e.start[istr].max()<e.start[iste].min()
  ztr=[np.ones(istr.sum())];zte=[np.ones(iste.sum())]
  for j,c in enumerate(names):
   v=X[:,j];vt=v[istr];fin=np.isfinite(vt);assert fin.all() and np.isfinite(v[iste]).all(),c
   # Frozen winsorization and scaling are fitted within this event type and train window.
   a,b=np.quantile(vt,[.005,.995]);vv=np.clip(vt,a,b);mu=vv.mean();sd=vv.std() or 1.
   ztr.append((vv-mu)/sd);zte.append((np.clip(v[iste],a,b)-mu)/sd)
  Ztr=np.column_stack(ztr);Zte=np.column_stack(zte);std=Ztr.std(0)
  Ytr=np.column_stack([np.clip(Y[istr,j],*np.quantile(Y[istr,j],[.01,.99])) for j in range(2)])
  G=Ztr.T@Ztr;xy=Ztr.T@Ytr
  out=pd.DataFrame({'event_id':e.event_id[iste].to_numpy(),'day':e.day[iste].to_numpy()})
  for j,leg in enumerate(['spot','perp']):
   out[leg+'_actual']=Y[iste,j].astype('float32')
   for base,extra in [('B0',[]),('B1',[11,12]),('B2',[11,12,13])]:
    for mode in ['base','full']:
     own=list(range(1,6)) if leg=='spot' else list(range(6,11))
     idx=[0]+[i for i in ((list(range(1,11)) if mode=='full' else own)+extra) if std[i]>1e-12]
     beta,_=solve(G[np.ix_(idx,idx)],xy[idx,j])
     if beta is None:beta=np.linalg.lstsq(Ztr[:,idx],Ytr[:,j],rcond=None)[0]
     out[f'{base}_{leg}_{mode}']=(Zte[:,idx]@beta).astype('float32')
  ref=pd.read_parquet(refpath(m,group))
  assert out.event_id.tolist()==ref.event_id.tolist(),(m,group,'event order')
  for leg,lg in [('spot','cs'),('perp','cp')]:
   for mode,suffix in [('actual','actual'),('base','B1s_own'),('full','B1s')]:
    new=out[leg+'_actual' if mode=='actual' else f'B0_{leg}_{mode}'].to_numpy(float)
    old=ref[f'Y_{lg}_bps_{suffix}'].to_numpy(float)
    checks.append(dict(month=m,event_type=group,leg=leg,mode=mode,max_prediction_error=float(np.abs(new-old).max()),n=len(out)))
  out.to_parquet(OUT/'predictions'/f'{m}_{group}.parquet',index=False)
  audits.append(dict(month=m,event_type=group,n_train=int(istr.sum()),n_test=int(iste.sum()),train=tr,train_end=int(train_end)))
 csv(checks,f'checks/prediction_parity_{m}.csv')
 (OUT/'checks'/f'fit_{m}.json').write_text(json.dumps(dict(job=os.environ['SLURM_JOB_ID'],elapsed_s=time.time()-started,maxrss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,inputs=manifest,fits=audits),indent=2))
 print(m,audits,'elapsed',time.time()-started,flush=True)
def values(s):
 outputs=[]
 for j in [0,9]:
  n,y,yy,b,bb,by,f,ff,fy=np.moveaxis(s[...,j:j+9],-1,0)
  bc=corr(n,b,y,bb,yy,by);fc=corr(n,f,y,ff,yy,fy)
  outputs.extend([bc,fc,fc-bc])
 return np.stack(outputs,axis=-1)
def evaluate(d,base,seed=SEED):
 arrays=[]
 for leg in ['spot','perp']:
  y=d[leg+'_actual'].to_numpy(float);b=d[f'{base}_{leg}_base'].to_numpy(float);f=d[f'{base}_{leg}_full'].to_numpy(float)
  arrays.extend([np.ones(len(y)),y,y*y,b,b*b,b*y,f,f*f,f*y])
 _,a=daily(d,arrays);v=values(a.sum(0));rng=np.random.default_rng(seed);n=len(a);b=min(7,n);nb=(n+b-1)//b;bs=[]
 for k in range(0,9999,128):
  starts=rng.integers(0,n-b+1,(min(128,9999-k),nb));ix=(starts[:,:,None]+np.arange(b)).reshape(len(starts),-1)[:,:n]
  bs.append(values(a[ix].sum(1)))
 bs=np.concatenate(bs);ci=np.quantile(bs,[.025,.975],axis=0)
 diffci=np.quantile(bs[:,2]-bs[:,5],[.025,.975])
 return v,ci,diffci
def aggregate():
 homecheck();rows=[];checks=[];levels=[]
 for m in MONTHS:
  audit=json.loads((OUT/'checks'/f'fit_{m}.json').read_text())
  for rec in audit['inputs']:
   st=Path(rec['path']).stat()
   assert st.st_size==rec['bytes'] and st.st_mtime_ns==rec['mtime_ns'],rec['path']
 hist=pd.read_csv(BASE/'results/2026-12-05_rerun23_lead_stability/tables/A_period_ic_directions.csv',float_precision='round_trip')
 histlev=pd.read_csv(BASE/'results/2026-12-05_rerun23_lead_stability/tables/A_period_ic_levels.csv',float_precision='round_trip')
 ledger=pd.read_csv(BASE/'paper/ledger/ledger.csv',float_precision='round_trip').set_index('id')
 oldmap={'P1':'P0','P2':'P1','P3a':'P2a','P3b':'P2b','P3c':'P2c'}
 oos=pd.read_csv(BASE/'results/2026-12-07_lead_ic2026/tables/lead_ic_2026.csv',float_precision='round_trip')
 def check(label,x,y,tol=1e-9):checks.append(dict(check=label,recomputed=float(x),reference=float(y),abs_diff=abs(float(x)-float(y)),tolerance=tol,passed=abs(float(x)-float(y))<=tol))
 for group in GROUPS:
  data=pd.concat([pd.read_parquet(OUT/'predictions'/f'{m}_{group}.parquet') for m in MONTHS],ignore_index=True)
  assert data.event_id.is_unique
  for period,(lo,hi) in PERIODS.items():
   d=data[data.day.ge(lo)&data.day.lt(hi)]
   for base in ['B0','B1','B2']:
    v,ci,di=evaluate(d,base);ratio=v[2]/v[5] if v[5]>.01 else np.nan
    for j,leg in [(0,'spot'),(3,'perp')]:
     rows.append(dict(base=base,period=period,event_type=group,leg=leg,ic_base=v[j],ic_full=v[j+1],gain=v[j+2],lo=ci[0,j+2],hi=ci[1,j+2],ratio=ratio,diff_spot_minus_perp=v[2]-v[5],diff_lo=di[0],diff_hi=di[1],n=len(d),seed=SEED,reps=9999))
     levels.append(dict(base=base,period=period,event_type=group,leg=leg,ic_base_lo=ci[0,j],ic_base_hi=ci[1,j],ic_full_lo=ci[0,j+1],ic_full_hi=ci[1,j+1],n_days=d.day.nunique(),ratio_status='denominator too small' if v[5]<=.01 else 'reported',denominator_gain=v[5]))
    if base=='B0' and period!='ALL':
     if period=='2026':ref=oos[oos.subset.eq(group)].iloc[0]
     else:
      old=oldmap.get(period,'P3');scheme='legacy3' if period=='P3' else 'paper5'
      ref=hist.query("feature_set=='legacy' and version=='B' and horizon==5 and target_scale=='bps' and period_scheme==@scheme and period==@old and subset==@group").iloc[0]
      le=histlev.query("feature_set=='legacy' and version=='B' and horizon==5 and target_scale=='bps' and period_scheme==@scheme and period==@old and subset==@group")
      for j,lg in [(0,'cs'),(3,'cp')]:
       rr=le[le.target.eq(f'Y_{lg}_bps')].iloc[0]
       for q,c in enumerate(['base_ic','full_ic','delta_ic']):check(f'{group}/{period}/{lg}/{c}',v[j+q],rr[c])
     for idx,c in [(2,'delta_ic_spot'),(5,'delta_ic_perp')]:check(f'{group}/{period}/{c}',v[idx],ref[c])
     check(f'{group}/{period}/ratio',v[2]/v[5],ref['ratio'])
     check(f'{group}/{period}/n',len(d),ref['n'])
     # Identical original seed is a deterministic parity check on the interval engine.
     _,oldci,olddi=evaluate(d,base,20261212 if period=='2026' else 20261252)
     for j,c in [(0,'diff_ci_lo'),(1,'diff_ci_hi')]:check(f'{group}/{period}/{c}/original_seed',olddi[j],ref[c])
     if period in oldmap or period=='2026':
      short=group.split('_')[0]
      for val,metric in [(v[2],'gain_spot'),(v[5],'gain_perp'),(v[2]/v[5],'ratio')]:check(f'p87.ic.{short}.{period}.{metric}',val,ledger.loc[f'p87.ic.{short}.{period}.{metric}','value'])
    print(group,period,base,'gains',v[[2,5]],'diffCI',di,flush=True)
 csv(rows,'tables/lead_d_base.csv');csv(levels,'tables/ic_level_intervals.csv');csv(checks,'tables/reconciliation.csv')
 assert all(r['passed'] for r in checks), 'B0 parity failed'
 import hashlib
 sources=['code/lead_d_base/compute.py','code/missing_v4/signal_wf_v4.py','code/driver_v8/refit.py','code/final23_models/common.py','code/regime_v9/common.py','code/rerun23_lead/common.py','code/rerun23_lead/ic_increment.py']
 (OUT/'checks/aggregate.json').write_text(json.dumps(dict(job=os.environ['SLURM_JOB_ID'],all_checks_passed=True,seed=SEED,reps=9999,block=7,home_bytes=homecheck(),inputs_unchanged=True,source_sha256={p:hashlib.sha256((BASE/p).read_bytes()).hexdigest() for p in sources}),indent=2))
if __name__=='__main__':
 assert os.environ.get('SLURM_JOB_ID'),'Slurm required'
 if sys.argv[1]=='fit':fit(int(os.environ['SLURM_ARRAY_TASK_ID']))
 else:aggregate()
