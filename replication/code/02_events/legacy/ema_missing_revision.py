# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
_fin_sys.path.insert(0, str(_fin_package / "code/01_data"))
from stage_io import frame as _atomic_frame, text as _atomic_text
from pathlib import Path
import os,sys,json
import numpy as np,pandas as pd
from numba import njit
R=Path(_fin_config.resolve('data', ''));B=R/'derived/all_months_v1/prices';O=R/'derived/ema_missing_revision_v1';P=R/'eda/events/stage2_new_design/missing_revision';O.mkdir(parents=True,exist_ok=True);P.mkdir(parents=True,exist_ok=True)
MONTHS=pd.date_range('2020-01-01','2025-12-01',freq='MS').strftime('%Y-%m').tolist();MONTHS=os.environ.get('FIN516_MONTHS',','.join(MONTHS)).split(',');CAPS=[5,10,30,60];W=120;HALF=10.;EPS=1e-10
NAMES=['current_VWAP_missing','initializing','too_few_basis','too_few_residuals','scale_zero','eligible']
@njit
def estimate(b,stale,cap,strict):
 n=len(b);status=np.zeros(n,np.uint8);muout=np.full(n,np.nan);resout=np.full(n,np.nan);resetout=np.zeros(n,np.uint8);firstout=np.full(n,-1,np.int32);nc=np.zeros(n,np.int16);nr=np.zeros(n,np.int16)
 bp=np.zeros(W);bg=np.zeros(W,np.uint8);rp=np.zeros(W);rg=np.zeros(W,np.uint8);rz=np.zeros(W,np.uint8);lam=2.**(-1/HALF);tail=lam**W;maxz=(1-tail)/(1-lam);sz=0.;ss=0.;rsz=0.;rzero=0.;cnt=0;rcnt=0;first=-1
 for i in range(n):
  current=np.isfinite(b[i])
  if not strict and stale[i]>cap:
   if first>=0:
    resetout[i]=1;bp[:]=0;bg[:]=0;rp[:]=0;rg[:]=0;rz[:]=0;sz=0.;ss=0.;rsz=0.;rzero=0.;cnt=0;rcnt=0;first=-1
  firstout[i]=first;nc[i]=cnt;nr[i]=rcnt
  mu=ss/sz if sz>1e-12 else np.nan
  if strict and (i<W or sz/maxz<.95):mu=np.nan
  muout[i]=mu
  residual=abs(b[i]-mu) if current and np.isfinite(mu) else np.nan
  if np.isfinite(residual) and residual<=EPS:residual=0.
  resout[i]=residual
  if not current:status[i]=0
  elif strict:
   if i<2*W:status[i]=1
   elif not np.isfinite(mu):status[i]=2
   elif rsz/maxz<.95:status[i]=3
   elif rzero>=.5*rsz-1e-12:status[i]=4
   else:status[i]=5
  else:
   if first<0 or i-first<60:status[i]=1
   elif cnt<20:status[i]=2
   elif rcnt<20:status[i]=3
   elif rsz<=1e-12 or rzero>=.5*rsz-1e-12:status[i]=4
   else:status[i]=5
  # Update AFTER judging current endpoint: histories remain strictly preceding.
  slot=i%W;old=bg[slot];oldr=rg[slot];oldz=rz[slot]
  ss=lam*ss-tail*bp[slot]+(b[i] if current else 0.)
  sz=lam*sz-tail*old+(1. if current else 0.)
  cnt=cnt-old+(1 if current else 0);bp[slot]=b[i] if current else 0.;bg[slot]=1 if current else 0
  rr=np.isfinite(residual);zz=rr and residual==0.
  rsz=lam*rsz-tail*oldr+(1. if rr else 0.);rzero=lam*rzero-tail*oldz+(1. if zz else 0.)
  rcnt=rcnt-oldr+(1 if rr else 0);rp[slot]=residual if rr else 0.;rg[slot]=1 if rr else 0;rz[slot]=1 if zz else 0
  if current and first<0:first=i
  # Remove rounding drift once windows contain zero observations.
  if cnt==0:ss=0.;sz=0.
  if rcnt==0:rsz=0.;rzero=0.
 return status,muout,resout,resetout,firstout,nc,nr

def load(month):
 left=pd.Timestamp(month+'-01',tz='UTC');right=left+pd.offsets.MonthBegin();n=int((right-left).total_seconds());pad=3600;clock=left.value//10**9-pad+1+np.arange(n+pad,dtype=np.int64);grid=clock*1000000-1;prices=[];times=[]
 for market in ['spot','perp']:
  frames=[]
  for mo in sorted(set(pd.to_datetime(grid[[0,-1]],unit='us',utc=True).strftime('%Y-%m'))):
   path=B/mo/(market+'.parquet')
   if path.exists():frames.append(pd.read_parquet(path,columns=['grid_us','vwap1','last_us'],filters=[('grid_us','>=',int(grid[0])),('grid_us','<=',int(grid[-1]))]))
  d=pd.concat(frames).set_index('grid_us').reindex(grid);p=d.vwap1.to_numpy();prices.append(np.where(p>0,p,np.nan));tm=d.last_us.to_numpy();tm=np.where(tm>=0,tm,np.nan);tm=pd.Series(tm).ffill().to_numpy();times.append(tm)
 b=1e4*np.log(prices[1]/prices[0]);age=np.maximum((grid-times[0])/1e6,(grid-times[1])/1e6);age=np.where(np.isfinite(age),age,np.inf);return clock,b,age,pad,n

def weighted_median(v,w):
 ok=np.isfinite(v);v=v[ok];w=w[ok]
 if not len(v):return np.nan
 ix=np.argsort(v);return v[ix[np.searchsorted(np.cumsum(w[ix]),w.sum()/2)]]

def worker():
 mo=MONTHS[int(os.environ['SLURM_ARRAY_TASK_ID'])];clock,b,age,pad,n=load(mo);out=O/mo;out.mkdir(parents=True,exist_ok=True);daily=[];summ=[];selected=json.loads((R/'eda/events/stage2_random_20261123/selection.json').read_text())['examples'];checks=0
 for name,cap,strict in [('old95',1e99,True)]+[(f'reset{c}',c,False) for c in CAPS]:
  status,mu,residual,resets,first,nc,nr=estimate(b,age,cap,strict);codes=status[pad:];counts=np.bincount(codes,minlength=6);assert counts.sum()==n;assert counts[0]==int((~np.isfinite(b[pad:])).sum());checks+=2
  for day in range(n//86400):
   a=pad+day*86400;z=a+86400;cnt=np.bincount(status[a:z],minlength=6);row=dict(month=mo,day=(pd.Timestamp(mo+'-01')+pd.Timedelta(days=day)).strftime('%Y-%m-%d'),scheme=name,calendar_N=86400,resets=int(resets[a:z].sum()),**dict(zip(NAMES,map(int,cnt))));daily.append(row)
  summ.append(dict(month=mo,scheme=name,calendar_N=n,resets=int(resets[pad:].sum()),**dict(zip(NAMES,map(int,counts)))))
  # Save exact numeric sigma only for original random windows; full coverage is
  # computed exactly from weighted zero mass, avoiding unnecessary 190M medians.
  for e in selected:
   if e['month']!=mo:continue
   ii=np.flatnonzero((clock>=int(e['clock'])-60)&(clock<=int(e['clock'])+180));sig=[]
   for i in ii:
    a=max(0,i-W)
    if not strict:a=max(a,int(first[i])) if first[i]>=0 else i
    ix=np.arange(a,i);v=residual[ix];w=2.**(-(i-1-ix)/HALF);s=1.4826*weighted_median(v,w) if len(ix) else np.nan
    if strict and (i<2*W or w[np.isfinite(v)].sum()/((1-2.**(-W/HALF))/(1-2.**(-1/HALF)))<.95):s=np.nan
    sig.append(s)
    if status[i]==5:assert np.isfinite(s) and s>0;checks+=1
   trace=pd.DataFrame(dict(case=e['case'],scheme=name,clock=clock[ii],offset_s=clock[ii]-int(e['clock']),basis=b[ii],mu=mu[ii],sigma=sig,status=status[ii],reason=[NAMES[j] for j in status[ii]],basis_count=nc[ii],residual_count=nr[ii],first_observation_clock=np.where(first[ii]>=0,clock[np.maximum(first[ii],0)],-1)))
   _atomic_frame(trace,'to_csv',out/f'example_{e["case"]}_{name}.csv', index=False)
  print('COVERAGE',mo,name,int(counts[5]),'resets',int(resets[pad:].sum()),flush=True)
  del status,mu,residual,resets,first,nc,nr
 _atomic_frame(pd.DataFrame(daily),'to_csv',out/'daily.csv', index=False);_atomic_frame(pd.DataFrame(summ),'to_csv',out/'summary.csv', index=False);_atomic_text(out/'validation.json',json.dumps(dict(month=mo,checks=checks,prior_history_pad_seconds=pad,calendar_n=n),indent=2))

def aggregate():
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 rows=pd.concat([pd.read_csv(O/mo/'summary.csv') for mo in MONTHS],ignore_index=True);daily=pd.concat([pd.read_csv(O/mo/'daily.csv') for mo in MONTHS],ignore_index=True);total=rows.groupby('scheme').sum(numeric_only=True).reset_index();annual=rows.assign(year=rows.month.str[:4]).groupby(['year','scheme']).sum(numeric_only=True).reset_index()
 for d in [rows,total,annual]:d['eligible_pct']=100*d.eligible/d.calendar_N;d['raw_available']=d.calendar_N-d.current_VWAP_missing;d['eligible_of_observed_pct']=100*d.eligible/d.raw_available;d['extra_history_loss']=d.raw_available-d.eligible
 for name,d in [('monthly',rows),('daily',daily),('total',total),('annual',annual)]:_atomic_frame(d,'to_csv',P/(name+'.csv'), index=False)
 assert (total.calendar_N==189388800).all();assert total.current_VWAP_missing.nunique()==1;assert int(total.current_VWAP_missing.iloc[0])==19662306
 # Exact old-example readback and standalone scalar checks for new traces.
 checks=0;examples=[]
 for c in 'ABCDEF':
  e=next(x for x in json.loads((R/'eda/events/stage2_random_20261123/selection.json').read_text())['examples'] if x['case']==c);mo=e['month'];parts=[]
  for name in ['old95']+[f'reset{x}' for x in CAPS]:
   d=pd.read_csv(O/mo/f'example_{c}_{name}.csv');_atomic_frame(d,'to_csv',P/f'example_{c}_{name}.csv', index=False);parts.append(d);examples.append(dict(case=c,scheme=name,N=len(d),raw_available=int(d.basis.notna().sum()),**{v:int((d.reason==v).sum()) for v in NAMES}));assert len(d)==241;checks+=1
   if name=='old95':
    old=pd.read_csv(R/f'eda/events/stage2_new_design/vwap_ema/paths_{c}.csv');old=old[(old.price_source=='vwap1')&(old.half_life_s==10)];assert np.allclose(old.mu,d.mu,equal_nan=True,atol=1e-8);assert np.allclose(old.sigma,d.sigma,equal_nan=True,atol=1e-8);checks+=2
  fig,axs=plt.subplots(3,1,figsize=(12,8),sharex=True)
  for ax,name,title in zip(axs,['old95','reset10','reset30'],['Original: two 95% history screens','Revised: 10s single-market reset','Sensitivity: 30s single-market reset']):
   d=next(x for x in parts if x.scheme.iloc[0]==name);good=d.status==5;ax.plot(d.offset_s,d.basis,color='#7246a6',lw=1,label='1s VWAP basis');ax.plot(d.offset_s,d.mu,color='#2673b8',lw=1,label='Historical EMA');sig=d.sigma.where(good);ax.fill_between(d.offset_s,d.mu-2*sig,d.mu+2*sig,color='#73b688',alpha=.3,label='Eligible 2-sigma band');ax.set_title(f'{title}: {good.sum()}/241 eligible');ax.set_ylabel('Basis, bps');ax.grid(alpha=.2)
  axs[0].legend(fontsize=8);axs[-1].set_xlabel('Seconds from original random origin');fig.suptitle(f'Window {c}: same observations, revised history handling\nCenter / scale half-lives 10s / 10s, lookback120s');fig.tight_layout(rect=(0,0,1,.93));fig.savefig(P/f'example_{c}.png',dpi=150);plt.close(fig)
 _atomic_frame(pd.DataFrame(examples),'to_csv',P/'examples_summary.csv', index=False)
 fig,axs=plt.subplots(2,1,figsize=(12,7),sharex=True)
 for name in ['old95','reset5','reset10','reset30','reset60']:
  d=rows[rows.scheme==name];axs[0].plot(range(72),d.eligible_pct,label=name);axs[1].plot(range(72),d.eligible_of_observed_pct,label=name)
 for ax in axs:ax.legend(ncol=5,fontsize=8);ax.grid(alpha=.2)
 axs[0].set_ylabel('Eligible / calendar seconds, %');axs[1].set_ylabel('Eligible / observed VWAP seconds, %');axs[1].set_xticks(range(0,72,6),[MONTHS[i] for i in range(0,72,6)],rotation=40);fig.tight_layout();fig.savefig(P/'coverage_monthly.png',dpi=150);plt.close(fig)
 def image(name):return f'<a href="{name}.png"><img src="{name}.png"></a>'

if __name__=='__main__':worker() if sys.argv[1]=='month' else aggregate()
