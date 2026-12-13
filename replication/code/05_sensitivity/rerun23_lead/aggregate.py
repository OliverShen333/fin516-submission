# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
from common import *
import types
def a():
 assert (WORK/'checks/A_legacy_pass.json').exists() and (WORK/'checks/A_pilot_pass.json').exists()
 import lead_metrics as mod
 rows=[]
 for h in [1,5]:
  for version in ['A','B']:
   for group in ['all','perp_dominant','spot_dominant']:
    fitgroup='all' if version=='A' or group=='all' else group
    df=pd.concat([pd.read_parquet(WORK/'fits'/f'{m}_{fitgroup}_h{h}.parquet') for m in VAL],ignore_index=True)
    if group!='all':df=df.loc[df.driver==group]
    out,_=mod.evaluate(df,h,'K5S',version,'all' if group=='all' else 'driver',group)
    for r in out:r.update(feature_set='final23',definition='18→23; L0 denominator',ratio_interval='Added paired seven-day bootstrap',all_B_equals_A=version=='B' and group=='all')
    rows+=out
 final=pd.DataFrame(rows);legacy=pd.read_csv(WORK/'parts/A_legacy.csv');legacy=legacy.loc[legacy.subset.isin(['all','perp_dominant','spot_dominant'])];extra=legacy[(legacy.version=='A')&(legacy.subset=='all')].copy();extra['version']='B';legacy=pd.concat([legacy,extra],ignore_index=True);legacy['definition']='5→10 lags; L0 denominator'
 csv(pd.concat([legacy,final],ignore_index=True),RESULT/'tables/A_lead.csv')
 diff(legacy,final,['version','horizon','target_scale','subset'],['inc_spot','inc_perp','diff','ratio'],'A_lead_delta')
def diff(old,new,keys,cols,name):
 z=new.merge(old,on=keys,suffixes=('_final23','_legacy'),validate='one_to_one');z['feature_set']='final23';z['comparison']='final23-minus-legacy'
 for c in cols:z[c+'_delta']=z[c+'_final23']-z[c+'_legacy']
 csv(z,RESULT/'tables'/f'{name}.csv')
def b():
 for name in ['monthly','full','period','c1','c2','breakpoint','outliers','event_monthly_metrics']:
  old=pd.read_csv(WORK/f'B_legacy/tables/{name}.csv');new=pd.read_csv(WORK/f'B_final23/tables/{name}.csv');csv(pd.concat([old,new],ignore_index=True),RESULT/'tables'/f'B_{name}.csv')
  if name in ['c1','c2']:
   keys=mc.KEY+['period']+(['metric'] if name=='c1' else []);cols=['coverage','period_value'] if name=='c1' else ['slope_per_month','ci_lo','ci_hi'];diff(old,new,keys,cols,f'B_{name}_delta')
  elif name in ['monthly','full','period']:
   keys=mc.KEY+['metric']+(['month','period'] if name=='monthly' else ['month'] if name=='full' else ['period']);diff(old,new,keys,['r2','ic','ci_lo','ci_hi'],f'B_{name}_delta')
  elif name=='breakpoint':diff(old,new,['horizon','breakpoint_month'],['rss','left_mean','right_mean'],f'B_{name}_delta')
  elif name=='event_monthly_metrics':diff(old,new,mc.KEY+['month','period','metric'],['value'],f'B_{name}_delta')
def c():
 assert (WORK/'checks/C_legacy_pass.json').exists();rows=[];dk=[];oldmetrics=pd.read_csv(WORK/'parts/C_legacy_period.csv')
 for feature in ['legacy','final23']:
  df=pd.concat([pred(m,5,feature) for m in VAL],ignore_index=True)
  for p in PERIODS:
   if p=='P2':continue
   sub=df.loc[pmask(df,p)]
   # Reproduce the original period-specific PCG64 substream and target/layer draw order.
   original_rng=np.random.Generator(np.random.PCG64(20261252).jumped(list(PERIODS).index(p)))
   original_intervals={}
   for target in rc.TARGETS:
    template=sub['Y_cs_norm_actual'].to_numpy() if target=='Y_diff_norm' else sub[target+'_actual'].to_numpy()
    dummy=rc.sums_by_day(sub,[np.ones(len(template))])[1]
    for layer in ['B1s','FULL1s']:
     if target in ['Y_cs_norm','Y_cs_bps'] and layer=='FULL1s':
      a=rc.daily_metrics(sub,target,'FULL1s');z=rc.metric_values(rc.boot(a,5,original_rng));original_intervals[target]=np.quantile(z[:,0],[.025,.975])
     else:
      # Only advance the historical RNG; no additional result is estimated.
      for ignored in rc.samples(dummy,5,original_rng):pass
   for t in ['Y_cs_norm','Y_cs_bps']:
    y=sub[t+'_actual'].to_numpy();x=sub[t+'_FULL1s'].to_numpy();l0=sub[t+'_L0'].to_numpy();se=rc.squared(y,x);st=rc.squared(y,l0);yf=y.astype(float);xf=x.astype(float)
    _,ar=f23.daily(sub,[np.ones(len(y)),yf,yf*yf,xf,xf*xf,yf*xf,se,st]);s=ar.sum(0)
    def vals(v):
     n,yy,yyy,xx,xxx,xy,ee,tt=np.moveaxis(v,-1,0);cc=rc.corr(n,xx,yy,xxx,yyy,xy)
     return np.stack([1-ee/tt,1-ee/(yyy-yy*yy/n),cc,cc*cc],axis=-1)
    v=vals(s);bs=np.concatenate([vals(z) for z in samples(ar,5,7)]);ci=np.quantile(bs,[.025,.975],axis=0);r=dict(period=p,horizon=5,target=t,layer='FULL1s',n=len(sub),feature_set=feature,y_mean=float(yf.mean()),l0_mean=float(l0.astype(float).mean()))
    for j,name in enumerate(['r2_train','r2_centered','ic','ic2']):r[name]=v[j];r[name+'_ci_lo']=ci[0,j];r[name+'_ci_hi']=ci[1,j]
    r['r2_train_ci_lo'],r['r2_train_ci_hi']=original_intervals[t]
    if feature=='legacy':
     old=oldmetrics[(oldmetrics.period==p)&(oldmetrics.target==t)&(oldmetrics.layer=='FULL1s')].iloc[0];assert abs(v[0]-old.r2)<1e-9 and abs(v[2]-old.ic)<1e-9
     assert np.max(abs(original_intervals[t]-[old.r2_ci_lo,old.r2_ci_hi]))<1e-9
    rows.append(r)
    if t.endswith('norm'):
     for k in [0,1,2]:
      w=sub.D.to_numpy()**k;dk.append(dict(period=p,horizon=5,target=t,layer='FULL1s',k=k,n=len(sub),r2=1-(w*se).sum()/(w*st).sum(),feature_set=feature))
 csv(rows,RESULT/'tables/C_period_levels.csv');csv(dk,RESULT/'tables/C_dk_weighted.csv');z=pd.DataFrame(rows);diff(z[z.feature_set=='legacy'],z[z.feature_set=='final23'],['period','horizon','target'],['r2_train','r2_centered','ic','ic2'],'C_period_levels_delta');z=pd.DataFrame(dk);diff(z[z.feature_set=='legacy'],z[z.feature_set=='final23'],['period','horizon','target','k'],['r2'],'C_dk_weighted_delta')
def d():
 assert (WORK/'checks/D_full_pass.json').exists();rows=[]
 for h in [1,5]:
  df=pd.read_parquet(WORK/'fits'/f'D_P0_h{h}.parquet');wf=pd.concat([pred(m,h,'final23') for m in VAL],ignore_index=True);wf=wf.loc[pmask(wf,'P0')];assert set(df.event_id)==set(wf.event_id)
  for t in TARGETS:
   y=df[t+'_actual'].to_numpy();yr=wf[t+'_actual'].to_numpy();loo=1-rc.squared(y,df[t+'_FULL1s'].to_numpy()).sum()/rc.squared(y,df[t+'_L0'].to_numpy()).sum();wr=1-rc.squared(yr,wf[t+'_FULL1s'].to_numpy()).sum()/rc.squared(yr,wf[t+'_L0'].to_numpy()).sum();ratio,label=rc.r4(wr,loo)
   rows.append(dict(period='P0',horizon=h,target=t,layer='FULL1s',n=len(df),loo_r2=loo,rolling_r2=wr,ratio=ratio,verdict=label,post_hoc=True,feature_set='final23'))
 old=pd.read_csv(WORK/'parts/D_legacy.csv');old=old[old.layer=='FULL1s'];new=pd.DataFrame(rows);csv(pd.concat([old,new],ignore_index=True),RESULT/'tables/D_transfer.csv');diff(old,new,['period','horizon','target','layer'],['loo_r2','rolling_r2','ratio'],'D_transfer_delta')
def public_event_groups(frame):
 # The historical comparison uses the original split names. Publish the ledger keys
 # only at export, after the legacy gate.
 names = {
  'A boundary events (E14, E22)': 'A boundary events (E14, E22)',
  'B event windows containing a boundary month': 'B events whose windows include boundary months',
  'C clean event windows: other series': 'C events with clean windows, excluding M3',
  'C clean event windows: M3': 'C events with clean windows, M3',
  'Clean random months: other series': 'Random months with clean windows, excluding M3',
  'Clean random months: M3': 'Random months with clean windows, M3',
  'All random months: all series': 'Random months, all 22 months, all series',
 }
 if not frame.group.is_unique or set(frame.group) != set(names):
  raise ValueError('Unexpected clean event groups')
 return frame.assign(group=frame.group.map(names))

def e():
 for p in (WORK/'E_legacy/tables').glob('*.csv'):
  if p.name=='expected_signs.csv':continue
  old=pd.read_csv(p);new=pd.read_csv(WORK/'E_final23/tables'/p.name)
  if p.stem=='clean_vs_random':
   old,new=public_event_groups(old),public_event_groups(new)
  csv(pd.concat([old.assign(feature_set='legacy'),new.assign(feature_set='final23')],ignore_index=True),RESULT/'tables'/('E_'+p.name))
  if p.stem in ['event_set_vs_random','clean_vs_random']:
   keys=['series'] if p.stem=='event_set_vs_random' else ['group'];cols=['event_flag_share','null_flag_share','p_random_ge'] if p.stem=='event_set_vs_random' else ['n_cells','n_flag','share'];diff(old,new,keys,cols,'E_'+p.stem+'_delta')
 # events are unchanged registry metadata, including out-of-sample dates; no corresponding market data is accessed.
 registry=pd.read_csv(WORK/'E_legacy/events.csv');csv(pd.concat([registry.assign(feature_set='legacy'),registry.assign(feature_set='final23')],ignore_index=True),RESULT/'tables/E_events.csv')
if __name__=='__main__':
 assert os.environ.get('SLURM_JOB_ID');paths=init_audit();t0=time.perf_counter();mode=sys.argv[1]
 globals()[mode.lower()]();audited_done(paths,'aggregate_final23_'+mode,t0)
