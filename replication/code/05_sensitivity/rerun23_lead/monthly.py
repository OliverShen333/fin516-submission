"""One read per source month, all B cells and E model series together."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
from common import *
def build(k,feature):
 if feature=='final23':assert (WORK/'checks/B_legacy_pass.json').exists()
 dest=WORK/f'B_{feature}'/'months';dest.mkdir(parents=True,exist_ok=True)
 m=VAL[k];rows=[];events=[];parity=[]
 for h in [1,5]:
  df=pred(m,h,feature)
  # Already-audited O23 and supplemental O23 are checked on their common event subset.
  if feature=='final23':
   supp=pd.read_parquet(ROOT/'wf_v26_supp23/monthly'/f'{m}_h{h}.parquet')
   z=df.merge(supp,on='event_id',suffixes=('','_supp'),validate='one_to_one')
   assert len(z)==len(supp)
   for t in TARGETS:
    for suffix,other in [('_actual','_actual_supp'),('_L0','_L0_supp'),('_FULL1s','__frozen__O23')]:
     err=float(abs(z[t+suffix]-z[t+other]).max());parity.append(dict(month=m,horizon=h,target=t,column=suffix,n_common=len(z),n_final23=len(df),max_abs_diff=err,passed=err<=1e-9,feature_set=feature));assert err<=1e-9
  for idx,cell in enumerate(mc.CELLS):
   if cell['horizon']!=h:continue
   day,y,x,l0=ic.select(df,cell['driver'],cell['D_bin'],cell['role'],cell['scale'])
   days,di=np.unique(day,return_inverse=True)
   arrays=[np.ones(len(y)),mc.squared(y,x),mc.squared(y,l0)]+moments(y,x)[1:]
   a=np.column_stack([np.bincount(di,weights=v,minlength=len(days)) for v in arrays])
   tmp=pd.DataFrame(a,columns=['n','sse','l0_sse','x','y','xx','yy','xy']);tmp['day']=days;tmp['month']=m;tmp['cell']=idx;rows.append(tmp)
  # E needs exact within-month × period ranks, not ranks pooled across months.
  if h==5:
   for p in PERIODS:
    if p=='P2':continue
    sub=df.loc[pmask(df,p)]
    if not len(sub):continue
    for d in mc.DRIVERS:
     for role in mc.ROLES:
      day,y,x,l0=ic.select(sub,d,'all',role,'bps')
      a,_=ic.daily(day,y,x,l0);v=ic.values(a[ic.COLS].to_numpy().sum(0))
      for metric in ['ic','rank_ic']:events.append(dict(month=m,period=p,horizon=5,driver=d,D_bin='all',role=role,scale='bps',metric=metric,value=v[ic.METRICS.index(metric)],n=len(y)))
 out=dest/f'{m}_daily.parquet';assert not out.exists();pd.concat(rows,ignore_index=True).to_parquet(out,index=False,compression='zstd')
 csv(events,dest/f'{m}_event_metrics.csv',feature)
 if parity:csv(parity,WORK/'checks'/f'O23_parity_{m}.csv')
def summary(a,h,b,metric):
 if metric=='r2':return mc.summary(a[:,:3],h,b)
 ar=a[:,[0,3,4,5,6,7]];s=ar.sum(0);v=corr(s);bs=np.concatenate([corr(z) for z in samples(ar,h,b)]);lo,hi=np.nanquantile(bs,[.025,.975]);return dict(n=int(s[0]),ic=float(v),ci_lo=lo,ci_hi=hi,small_sample=s[0]<1000)
def stat(idx,feature):
 cell=mc.CELLS[idx];h=cell['horizon'];dest=WORK/f'B_{feature}'/'stats';dest.mkdir(parents=True,exist_ok=True)
 paths=sorted((WORK/f'B_{feature}/months').glob('*_daily.parquet'));df=pd.concat([pd.read_parquet(p,filters=[('cell','==',idx)]) for p in paths],ignore_index=True).sort_values('day');assert len(paths)==60
 cols=['n','sse','l0_sse','x','y','xx','yy','xy'];monthly=[];full=[];periods=[];coverage=[];trends=[];outliers=[]
 for metric in ['r2','ic']:
  for m in VAL:
   a=df.loc[df.month==m,cols].to_numpy(float);full.append(dict(month=m,metric=metric,**cell,**summary(a,h,3,metric)))
  for p in PERIODS:
   ss=df.loc[pmask(df,p)];periods.append(dict(period=p,metric=metric,**cell,**summary(ss[cols].to_numpy(float),h,7,metric)))
   for m,sub in ss.groupby('month',sort=True):monthly.append(dict(month=m,period=p,metric=metric,**cell,**summary(sub[cols].to_numpy(float),h,3,metric)))
 mon=pd.DataFrame(monthly);per=pd.DataFrame(periods)
 for metric in ['r2','ic']:
  for p in PERIODS:
   ss=mon[(mon.period==p)&(mon.metric==metric)];valid=ss.loc[(~ss.small_sample)&np.isfinite(ss[metric])&np.isfinite(ss.ci_lo)&np.isfinite(ss.ci_hi)];point=per.loc[(per.period==p)&(per.metric==metric),metric].iloc[0]
   covered=valid.ci_lo.le(point)&valid.ci_hi.ge(point);rate=covered.mean();label=('broad monthly consistency' if rate>=.9 else 'some months depart' if rate>=.7 else 'monthly inconsistency') if len(valid) else 'undetermined'
   coverage.append(dict(period=p,metric=metric,**cell,months_total=len(ss),months_eligible=len(valid),months_excluded=len(ss)-len(valid),months_covered=int(covered.sum()),coverage=rate,period_value=point,period_r2=point if metric=='r2' else np.nan,verdict=label,fee_window=p=='P1',formal_c1=p in ['P0','P2a','P2b','P2c'],definition='monthly CI covers pooled period '+metric))
   for r in valid.loc[~covered].to_dict('records'):outliers.append(dict(**r,period_value=point))
 for p in ['P0','P2']:
  ss=mon[(mon.period==p)&(mon.metric=='r2')];valid=ss.loc[(~ss.small_sample)&np.isfinite(ss.r2)];x=mc.monthnum(valid.month);y=valid.r2.to_numpy();w=valid.n.to_numpy(float);point=float(mc.slope(x,y,w));rng=np.random.default_rng(20261202+10*h);ids=rng.integers(0,len(x),(9999,len(x)));bs=mc.slope(x[ids],y[ids],w[ids]);lo,hi=np.nanquantile(bs,[.025,.975])
  trends.append(dict(period=p,**cell,months_total=len(ss),months_eligible=len(valid),months_excluded=len(ss)-len(valid),slope_per_month=point,ci_lo=lo,ci_hi=hi,verdict='trend detected' if lo>0 or hi<0 else 'no trend detected'))
 for name,rows in [('monthly',monthly),('full',full),('period',periods),('c1',coverage),('c2',trends),('outliers',outliers)]:csv(rows,dest/f'{idx:02d}_{name}.csv',feature)
def merge(feature):
 dest=WORK/f'B_{feature}'/'tables';dest.mkdir(parents=True,exist_ok=True);data={}
 for n in ['monthly','full','period','c1','c2','outliers']:
  paths=sorted((WORK/f'B_{feature}/stats').glob(f'*_{n}.csv'));assert len(paths)==72
  data[n]=pd.concat([pd.read_csv(p) for p in paths],ignore_index=True);csv(data[n],dest/f'{n}.csv')
 scans=[]
 for h in [1,5]:
  z=data['full'];z=z[(z.horizon==h)&(z.driver=='combined')&(z.D_bin=='>=1')&(z.role=='follower')&(z.scale=='bps')&(z.metric=='r2')].sort_values('month');z=z.loc[(~z.small_sample)&np.isfinite(z.r2)];x=z.r2.to_numpy();n=len(z);rows=[]
  for k in range(6,n-5):rows.append(dict(horizon=h,breakpoint_month=z.month.iloc[k],left_months=k,right_months=n-k,rss=float(((x[:k]-x[:k].mean())**2).sum()+((x[k:]-x[k:].mean())**2).sum()),left_mean=x[:k].mean(),right_mean=x[k:].mean(),months_excluded=60-n,exploratory=True,post_hoc=True))
  a=pd.DataFrame(rows);best=int(a.rss.idxmin())
  for i,r in a.iterrows():scans.append(dict(**r.to_dict(),best_breakpoint=a.loc[best,'breakpoint_month'],is_best=i==best,is_neighbor=abs(i-best)==1,is_requested_candidate=r.breakpoint_month in ['2022-07','2023-04']))
 csv(scans,dest/'breakpoint.csv',feature)
 ev=pd.concat([pd.read_csv(WORK/f'B_{feature}/months'/f'{m}_event_metrics.csv') for m in VAL],ignore_index=True);csv(ev,dest/'event_monthly_metrics.csv')
 if feature=='legacy':
  old=BASE/'results/2026-12-02_monthly_consistency/tables';keys=['horizon','driver','D_bin','role','scale']
  for n,file,extra,cols in [('monthly','monthly_leader_follower',['month','period'],['n','r2','ci_lo','ci_hi']),('full','monthly_full_calendar',['month'],['n','r2','ci_lo','ci_hi']),('period','period_leader_follower',['period'],['n','r2','ci_lo','ci_hi']),('c1','consistency_c1',['period'],['months_total','months_eligible','months_excluded','months_covered','coverage','period_r2']),('c2','trend_c2',['period'],['slope_per_month','ci_lo','ci_hi'])]:
   a=data[n];a=a[a.metric=='r2'] if 'metric' in a else a
   compare(a,pd.read_csv(old/f'{file}.csv'),keys+extra,cols,'B_'+n)
  compare(pd.DataFrame(scans),pd.read_csv(old/'breakpoint_c3.csv'),['horizon','breakpoint_month'],['rss','left_mean','right_mean','left_months','right_months'],'B_breakpoint')
  oldev=pd.read_csv(BASE/'results/2026-12-02_ic_metrics/tables/monthly_metrics.csv');oldev=oldev[(oldev.horizon==5)&(oldev.D_bin=='all')&(oldev.scale=='bps')&oldev.metric.isin(['ic','rank_ic'])&(oldev.period!='P2')]
  compare(ev,oldev,['month','period']+keys+['metric'],['n','value'],'B_E_IC_rank_points')
 savejson(WORK/'checks'/f'B_{feature}_pass.json',dict(passed=True,cells=72,months=60))
if __name__=='__main__':
 assert os.environ.get('SLURM_JOB_ID');paths=init_audit();t0=time.perf_counter();mode,feature=sys.argv[1:3];k=int(os.environ.get('SLURM_ARRAY_TASK_ID','0'))
 if mode=='months':
  for i in range(k*3,min(k*3+3,60)):build(i,feature)
 elif mode=='stats':
  for i in range(k*6,min(k*6+6,72)):stat(i,feature)
 elif mode=='merge':merge(feature)
 audited_done(paths,f'B_{feature}_{mode}_{k}',t0)
