"""Post-hoc sensitivity; frozen predictions, no fitting, Slurm only."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
from pathlib import Path
import ast, hashlib, json, os, sys, time, resource
import numpy as np
import pandas as pd
import pyarrow as pa
from scipy.stats import rankdata

BASE=Path(_fin_config.resolve('repo', ''))
ROOT=Path(_fin_config.resolve('data', 'derived/signal_dataset_v1'))
OUT=BASE/'results/2026-12-06_sensitivity'
TAB=OUT/'tables'; WORK=ROOT/'wf_v32_sensitivity'
assert os.environ.get('SLURM_JOB_ID'), 'Slurm required'
pa.set_cpu_count(2)
REPS=9999
PERIODS={'P1':('2020-01-01','2022-07-08'),'P2':('2022-07-08','2023-03-22'),
 'P3':('2023-03-22','2026-01-01'),'P3a':('2023-03-22','2024-01-01'),
 'P3b':('2024-01-01','2025-01-01'),'P3c':('2025-01-01','2026-01-01'),
 '2021-2025':('2021-01-01','2026-01-01'),'2026':('2026-01-01','2026-12-01')}
CANON={'P1':'P0','P2':'P1','P3':'P2','P3a':'P2a','P3b':'P2b','P3c':'P2c','2021-2025':'ALL'}
THRESHOLDS={'main':(1/3,2/3),'40_60':(.4,.6),'25_75':(.25,.75),'50_50':(.5,.5)}
DRIVERS=['spot_dominant','perp_dominant','balanced']
INPUTS={}; SOURCESETS={}; CHECKS=[]; AUDIT=[]

def put(d,name):
 p=TAB/(name+'.csv');pd.DataFrame(d).to_csv(p,index=False)
def read(p,columns=None):
 p=Path(p); st=p.stat();INPUTS[str(p)]={'path':str(p),'size_bytes':st.st_size,'mtime_ns':st.st_mtime_ns}
 return pd.read_parquet(p,columns=columns) if p.suffix=='.parquet' else pd.read_csv(p)
def sources(name,paths):
 SOURCESETS[name]=sorted(set(map(str,paths)));return name
def extract(path,names,ns):
 tree=ast.parse(path.read_text());nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
 assert len(nodes)==len(names)
 exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),ns)
def initialize():
 global daily,moments,metrics,role_arrays,cv
 ns=dict(np=np,pd=pd,rankdata=rankdata)
 extract(BASE/'code/final23_models/common.py',['daily'],ns)
 extract(BASE/'code/final23_models/evaluate.py',['moments','corr','metrics','role_arrays'],ns)
 daily,moments,metrics,role_arrays=[ns[k] for k in ['daily','moments','metrics','role_arrays']]
 cv=dict(np=np,pd=pd,COLS=['n','sum_D','sum_L','sum_F','F_pos','L_neg'],METRICS=['L_bps','F_bps','T_bps','L_ratio','F_ratio','T_ratio','F_positive_share','L_negative_share'],REPS=REPS,_weights={})
 extract(BASE/'code/convergence_v12/common.py',['daily','values','weights','summarize'],cv)
def months(years):return [f'{y}-{m:02d}' for y in years for m in range(1,13) if y!=2026 or m<=11]
def mask(d,p):
 a,b=PERIODS[p];return d.day.ge(a)&d.day.lt(b)
def labels(q,name):
 lo,hi=THRESHOLDS[name]
 return np.where(q>hi,'spot_dominant',np.where(q<lo,'perp_dominant','balanced')) if lo==hi else np.where(q>=hi,'spot_dominant',np.where(q<=lo,'perp_dominant','balanced'))
def check(label,new,old,source,column):
 new=float(new);old=float(old);err=abs(new-old)
 CHECKS.append(dict(check=label,column=column,new=new,reference=old,abs_error=err,tolerance=1e-9,passed=bool(np.isclose(new,old,rtol=0,atol=1e-9,equal_nan=True)),reference_source=source))
def draws(a,block,seed):
 rng=np.random.default_rng(seed);n=len(a);b=min(block,n);nb=(n+b-1)//b
 for k in range(0,REPS,128):
  starts=rng.integers(0,n-b+1,(min(128,REPS-k),nb));ix=(starts[:,:,None]+np.arange(b)).reshape(len(starts),-1)[:,:n]
  yield a[ix].sum(1)
def ci(x):return np.nanquantile(x,[.025,.975])

def load_events():
 frames=[]
 for m in months(range(2020,2027)):
  ep=ROOT/('dev' if m<'2025' else 'lockbox_'+m[:4])/(m+'.parquet')
  lp=ROOT/('wf_v30_oos2026/lags/K5' if m>='2026' else 'lags_v4/K5')/(m+'.parquet')
  e=read(ep,['event_id','month','day','driver','sign','D','q','spot_push_bps','perp_push_bps'])
  l=read(lp,['event_id','hist_ok_h1','ys_h5','yp_h5']);d=e.merge(l,on='event_id',validate='one_to_one',how='left',indicator=True)
  assert d._merge.eq('both').all();d=d[d.hist_ok_h1].copy()
  s=d.spot_push_bps.clip(lower=0).to_numpy();p=d.perp_push_bps.clip(lower=0).to_numpy();q=s/(s+p)
  assert np.isfinite(q).all() and d.D.gt(0).all()
  AUDIT.append(dict(month=m,kind='q_and_labels',n=len(d),q_max_abs_error=float(np.max(abs(q-d.q))),main_driver_mismatches=int((labels(q,'main')!=d.driver).sum()),q_equal_half=int((q==.5).sum()),q_equal_third=int((q==1/3).sum()),q_equal_two_thirds=int((q==2/3).sum())))
  d['q']=q;d['CS']=d.sign.to_numpy(float)*d.ys_h5.to_numpy(float);d['CP']=-d.sign.to_numpy(float)*d.yp_h5.to_numpy(float)
  frames.append(d[['event_id','month','day','driver','D','q','CS','CP']])
  sources('events_'+m,[ep,lp])
 d=pd.concat(frames,ignore_index=True);assert d.event_id.is_unique
 d.to_parquet(WORK/'events.parquet',index=False)
 return d
def load_predictions(e):
 frames=[]
 cols=['event_id','month','day','driver','D']+[f'Y_{leg}_bps{s}' for leg in ['cs','cp'] for s in ['_actual','_L0','__frozen__O23','__frozen__T23']]
 for m in months(range(2021,2027)):
  pp=ROOT/('wf_v30_oos2026/A/signal' if m>='2026' else 'wf_v21_final23/tasks')/(m+'_h5.parquet' if m>='2026' else m+'_h5_trees.parquet')
  d=read(pp,cols);n=len(d);d=d.merge(e[['event_id','q']],on='event_id',how='left',validate='one_to_one');assert len(d)==n and d.q.notna().all()
  frames.append(d);sources('predictions_'+m,[pp]+SOURCESETS['events_'+m])
 d=pd.concat(frames,ignore_index=True);assert d.event_id.is_unique
 d.to_parquet(WORK/'predictions.parquet',index=False);return d

def pred_estimate(d,role,block,seed):
 y=role_arrays(d,role,'bps');l0=role_arrays(d,role,'bps','L0')
 a=[daily(d,moments(y,role_arrays(d,role,'bps',m),l0))[1] for m in ['T23','O23']]
 pt=np.stack([metrics(x.sum(0)) for x in a]);packed=np.column_stack(a)
 bs=np.concatenate([np.stack([metrics(z[:,:19]),metrics(z[:,19:])],axis=1) for z in draws(packed,block,seed)])
 return pt,bs
def pmeta(d,p,block,seed):
 return dict(period=p,horizon=5,scale='bps',n=len(d),observed_days=d.day.nunique(),block_days=block,seed=seed,reps=REPS,source_set=sources('pred_period_'+p,[x for m in d.month.unique() for x in SOURCESETS['predictions_'+m]]))
def pred_rows(d,p,block):
 seed=20261256 if p=='2026' else 20261554
 pt,bs=pred_estimate(d,'following',block,seed);meta=pmeta(d,p,block,seed);rows=[]
 for name,point,v in [('tree_follow_ic',pt[0,0],bs[:,0,0]),('tree_minus_OLS_ic',pt[0,0]-pt[1,0],bs[:,0,0]-bs[:,1,0]),('tree_follow_r2_centered',pt[0,2],bs[:,0,2])]:
  lo,hi=ci(v);rows.append(dict(**meta,metric=name,value=point,lo=lo,hi=hi,width=hi-lo))
 return rows
def conv_rows(e,name):
 d=e.copy();d['driver']=labels(d.q.to_numpy(),name);spot=d.driver.eq('spot_dominant');d['L5']=np.where(spot,d.CS,d.CP);d['F5']=np.where(spot,d.CP,d.CS)
 composition=[];catch=[]
 for p in PERIODS:
  s=d[mask(d,p)]
  src=sources('event_period_'+p,[x for m in s.month.unique() for x in SOURCESETS['events_'+m]])
  for g in DRIVERS:
   z=s[s.driver==g];composition.append(dict(threshold=name,low=THRESHOLDS[name][0],high=THRESHOLDS[name][1],period=p,driver=g,n=len(z),denominator=len(s),share=len(z)/len(s),source_set=src))
   if g=='balanced':continue
   a=cv['daily'](z,5);r=cv['summarize'](a,5,7,dict(threshold=name,period=p,driver=g,source_set=src))
   catch.append({k:r[k] for k in ['threshold','period','driver','source_set','n','sum_D','sum_F','observed_days','seed','block_days','bootstrap_reps','F_ratio','F_ratio_lo','F_ratio_hi']})
 return composition,catch
def label_ic(d,name):
 d=d.copy();d['driver']=labels(d.q.to_numpy(),name);d=d[d.driver!='balanced'];rows=[]
 for p in PERIODS:
  z=d[mask(d,p)]
  for role in ['following','leading']:
   y=role_arrays(z,role,'bps');x=role_arrays(z,role,'bps','T23');l0=role_arrays(z,role,'bps','L0');a=daily(z,moments(y,x,l0))[1]
   rows.append(dict(threshold=name,period=p,horizon=5,scale='bps',role=role,n=len(z),ic=metrics(a.sum(0))[0],source_set=pmeta(z,p,7,20261256 if p=='2026' else 20261554)['source_set']))
 return rows

def lag_load(p):
 frames=[];paths=[]
 for m in months([2026] if p=='2026' else ([2025] if p=='P3c' else [2021,2022])):
  if p=='P1' and m>'2022-07':continue
  f=ROOT/('wf_v31_oos2026_desc/oos2026/predictions' if p=='2026' else 'wf_v4_K5/tasks')/(m+'_h5.parquet' if p=='2026' else m+'_h5_main_preds.parquet')
  d=read(f,['event_id','day']+[f'Y_{leg}_{scale}{s}' for scale in ['norm','bps'] for leg in ['cs','cp'] for s in ['_actual','_L0','_B1s_own','_B1s']]);d=d[mask(d,p)];frames.append(d);paths.append(f)
 sources('lag_'+p,paths);return pd.concat(frames,ignore_index=True)
def lead_rows(d,p,block):
 rows=[]
 for scale in ['norm','bps']:
  arrays=[]
  for leg in ['cs','cp']:
   y=d[f'Y_{leg}_{scale}_actual'].to_numpy()
   arrays.extend([(y-d[f'Y_{leg}_{scale}{s}'].to_numpy())**2 for s in ['_L0','_B1s_own','_B1s']])
  day,ix=np.unique(d.day.to_numpy(),return_inverse=True)
  # Exact original bincount order and separate own/full daily sums.
  a=np.column_stack([np.bincount(ix,v,minlength=len(day)) for v in arrays])
  def values(s):
   ds,os,fs,dp,op,fp=np.moveaxis(s,-1,0);sp=100*(os-fs)/ds;pp=100*(op-fp)/dp
   return np.stack([sp,pp,sp/pp],axis=-1)
  # Historical increments subtract daily SSE before summing, not sums of SSE.
  ar=np.column_stack([a[:,0],a[:,1]-a[:,2],a[:,3],a[:,4]-a[:,5]])
  def exact(s):
   ds,gs,dp,gp=np.moveaxis(s,-1,0);sp=100*gs/ds;pp=100*gp/dp;return np.stack([sp,pp,sp/pp],axis=-1)
  pt=exact(ar.sum(0));bs=np.concatenate([exact(s) for s in draws(ar,block,20261252)]);lo,hi=ci(bs[:,2]);dl,dh=ci(bs[:,1])
  rows.append(dict(period=p,horizon=5,scale=scale,subset='all',definition='lag-only K5 own -> both; training-L0 SSE denominator; inc_spot/inc_perp',n=len(d),observed_days=len(day),block_days=block,seed=20261252,reps=REPS,value=pt[2],lo=lo,hi=hi,width=hi-lo,inc_spot=pt[0],inc_perp=pt[1],denominator_lo=dl,denominator_hi=dh,denominator_ci_contains_zero=bool(dl<=0<=dh),bootstrap_denominator_nonpositive_share=float((bs[:,1]<=0).mean()),source_set='lag_'+p))
 return rows

def baseline(e,d):
 composition,catch=conv_rows(e,'main');ics=label_ic(d,'main');blocks=[];lags=[]
 refs=BASE/'results/2026-12-05_final23_models/tables'
 old=read(refs/'period_metrics.csv');old=old[(old.horizon==5)&(old.scale=='bps')&(old.driver=='combined')&(old.model=='T23')]
 oo=read(BASE/'results/2026-12-06_oos2026_run/tables/pooled_metrics.csv');oo=oo[(oo.protocol=='A')&(oo.horizon==5)&(oo.scale=='bps')&(oo.driver=='combined')&(oo.model=='T23')]
 for r in ics:
  p=r['period'];z=oo[oo.role==r['role']] if p=='2026' else old[(old.period==CANON[p])&(old.role==r['role'])]
  if len(z)==1:check('label_main_'+p+'_'+r['role'],r['ic'],z.iloc[0].ic,'pooled_metrics.csv' if p=='2026' else str(refs/'period_metrics.csv'),'ic')
  else:AUDIT.append(dict(kind='reference_absent',period=p,metric='tree_'+r['role']+'_ic',reason='No pooled P3 published in final23 period_metrics'))
 for p in ['2021-2025','2026']:
  z=d[mask(d,p)&d.driver.ne('balanced')];r=pred_rows(z,p,7);blocks+=r
  ref=oo[(oo.role=='following')].iloc[0] if p=='2026' else old[(old.period=='ALL')&(old.role=='following')].iloc[0]
  for row,col in [(r[0],'ic'),(r[2],'r2_centered')]:
   for dest,key in [('value',col),('lo',col+'_lo'),('hi',col+'_hi')]:check('block_main_'+p,row[dest],ref[key],str(refs/'period_metrics.csv') if p!='2026' else 'oos2026_run/pooled_metrics.csv',row['metric']+'_'+dest)
  if p=='2026':
   pair=read(BASE/'results/2026-12-06_oos2026_run/tables/pooled_paired.csv');pair=pair[(pair.protocol=='A')&(pair.horizon==5)&(pair.driver=='combined')&(pair.role=='following')&(pair.scale=='bps')&(pair.left=='T23')&(pair.right=='O23')].iloc[0]
   for dest,key in [('value','ic'),('lo','ic_lo'),('hi','ic_hi')]:check('paired_main_'+p,r[1][dest],pair[key],'oos2026_run/pooled_paired.csv',dest)
  else:
   ols=read(refs/'period_metrics.csv');ols=ols[(ols.period=='ALL')&(ols.horizon==5)&(ols.scale=='bps')&(ols.driver=='combined')&(ols.role=='following')&(ols.model=='O23')].iloc[0]
   for dest,key in [('value','vsT23_ic'),('lo','vsT23_ic_hi'),('hi','vsT23_ic_lo')]:check('paired_main_'+p,r[1][dest],-ols[key],str(refs/'period_metrics.csv'),dest)
 # All monthly combined following bp IC/R2 and paired IC, original 3-day rule.
 oldm=read(refs/'monthly_metrics.csv');oosm=read(BASE/'results/2026-12-06_oos2026_run/tables/monthly_metrics_2026-01_2026-11.csv');oosp=read(BASE/'results/2026-12-06_oos2026_run/tables/paired_metrics_2026-01_2026-11.csv')
 for m,z in d[d.driver!='balanced'].groupby('month',sort=True):
  if m<'2026':
   # Months spanning a regime boundary were historically separate cells.
   groups=[(p,z[mask(z,p)]) for p in ['P1','P2','P3a','P3b','P3c'] if len(z[mask(z,p)])]
  else:groups=[('2026',z)]
  for p,z in groups:
   pt,bs=pred_estimate(z,'following',3,20261256 if m>='2026' else 20261554)
   ref=oosm[(oosm.protocol=='A')&(oosm.month==m)&(oosm.horizon==5)&(oosm.driver=='combined')&(oosm.role=='following')&(oosm.scale=='bps')&(oosm.model=='T23')] if m>='2026' else oldm[(oldm.month==m)&(oldm.period==CANON[p])&(oldm.horizon==5)&(oldm.driver=='combined')&(oldm.role=='following')&(oldm.scale=='bps')&(oldm.model=='T23')]
   assert len(ref)==1,(m,p,len(ref));ref=ref.iloc[0]
   for j,key in [(0,'ic'),(2,'r2_centered')]:
    low,high=ci(bs[:,0,j]);
    for value,col in [(pt[0,j],key),(low,key+'_lo'),(high,key+'_hi')]:check('monthly_3day_'+m+'_'+p,value,ref[col],'oos2026 monthly_metrics' if m>='2026' else str(refs/'monthly_metrics.csv'),col)
 # Published catchup (raw-event P1 includes 2020).
 cr=BASE/'results/2026-12-03_convergence_monthly/tables/period.csv';co=read(cr)
 oc=read(BASE/'results/2026-12-06_oos2026_desc/tables/oos2026/catchup.csv')
 for r in catch:
  p=r['period']
  if p in ['P3','2021-2025']:continue
  z=oc[(oc['sample']=='overall')&(oc.horizon==5)&(oc.driver==r['driver'])] if p=='2026' else co[(co.period==CANON[p])&(co.horizon==5)&(co.driver==r['driver'])&(co.D_bin=='all')]
  assert len(z)==1
  for key in ['n','F_ratio','F_ratio_lo','F_ratio_hi']:check('catchup_main_'+p+'_'+r['driver'],r[key],z.iloc[0][key],str(cr) if p!='2026' else 'oos2026_desc/catchup.csv',key)
 # lag-only published reference, version A all, legacy K5; no relabeling.
 lr=read(BASE/'results/2026-12-05_rerun23_lead_stability/tables/A_period_r2.csv');lo=read(BASE/'results/2026-12-06_oos2026_desc/tables/oos2026/lead.csv')
 for p in ['P1','P3c','2026']:
  ld=lag_load(p);ld.to_parquet(WORK/('lag_'+p+'.parquet'),index=False);rows=lead_rows(ld,p,7);lags+=rows
  for r in rows:
   z=lo[(lo['sample']=='overall')&(lo.horizon==5)&(lo.target_scale==r['scale'])&(lo.subset=='all')] if p=='2026' else lr[(lr.feature_set=='legacy')&(lr.version=='A')&(lr.period_scheme=='paper5')&(lr.period==CANON[p])&(lr.horizon==5)&(lr.target_scale==r['scale'])&(lr.subset=='all')]
   assert len(z)==1
   for dest,key in [('value','ratio'),('lo','ratio_ci_lo'),('hi','ratio_ci_hi')]:check('lag_main_'+p+'_'+r['scale'],r[dest],z.iloc[0][key],'oos2026_desc/lead.csv' if p=='2026' else 'rerun23_lead_stability/A_period_r2.csv',dest)
 put(CHECKS,'baseline_reconciliation');put(AUDIT,'input_quality');put(composition,'label_composition');put(catch,'label_catchup');put(ics,'label_tree_ic');put(blocks,'block_model_metrics');put(lags,'block_lead_ratio')
 failures=[r for r in CHECKS if not r['passed']]
 assert not failures, json.dumps(failures,ensure_ascii=False)[:6000]
 (WORK/'BASELINE_PASSED.json').write_text(json.dumps(dict(job=os.environ['SLURM_JOB_ID'],checks=len(CHECKS),max_abs_error=max(r['abs_error'] for r in CHECKS),tolerance=1e-9,time=time.time()),indent=2))
 print('BASELINE PASSED',len(CHECKS),flush=True)
 return composition,catch,ics,blocks,lags

def main():
 t0=time.time();initialize();e=load_events();d=load_predictions(e)
 assert all(r.get('main_driver_mismatches',0)==0 and r.get('q_max_abs_error',0)<1e-9 for r in AUDIT)
 c,f,i,b,l=baseline(e,d)
 for name in ['40_60','25_75','50_50']:
  cc,ff=conv_rows(e,name);c+=cc;f+=ff;i+=label_ic(d,name);print('THRESHOLD DONE',name,flush=True)
 for block in [1,3,14,30]:
  for p in ['2021-2025','2026']:b+=pred_rows(d[mask(d,p)&d.driver.ne('balanced')],p,block)
  for p in ['P1','P3c','2026']:l+=lead_rows(read(WORK/('lag_'+p+'.parquet')),p,block)
  print('BLOCK DONE',block,flush=True)
 put(c,'label_composition');put(f,'label_catchup');put(i,'label_tree_ic');put(b,'block_model_metrics');put(l,'block_lead_ratio')
 (WORK/'COMPLETED.json').write_text(json.dumps(dict(job=os.environ['SLURM_JOB_ID'],wall_seconds=time.time()-t0,peak_rss_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,post_hoc=True,baseline_checks=len(CHECKS)),indent=2))
 print('COMPLETED',time.time()-t0,flush=True)

if __name__=='__main__':
 try:main()
 finally:
  put(INPUTS.values(),'input_manifest');put([dict(source_set=k,paths=json.dumps(v)) for k,v in SOURCESETS.items()],'source_sets')
  rows=[]
  for f in [Path(__file__),OUT/'run.sbatch']+[BASE/x for x in ['code/final23_models/common.py','code/final23_models/evaluate.py','code/final23_models/eval_mlp.py','code/convergence_v12/common.py','code/driver_v8/analyze.py','code/rerun23_lead/common.py','code/oos2026/metrics.py']]:rows.append(dict(path=str(f),sha256=hashlib.sha256(f.read_bytes()).hexdigest()))
  put(rows,'code_manifest')
