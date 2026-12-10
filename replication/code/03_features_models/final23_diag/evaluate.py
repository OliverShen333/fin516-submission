"""Day-block paired comparisons: full-minus-drop, raw held-out outcomes."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
from common import *
from fast_bootstrap import weighted_bootstrap

def moments(y,p,q):
 return np.column_stack([np.ones(len(y)),y,y*y,p,p*p,y*p,q,q*q,y*q,(y-q)**2-(y-p)**2])
def metric(a):
 n,sy,yy,sp,pp,yp,sq,qq,yq,d=a.T;vy=yy-sy*sy/n;vp=pp-sp*sp/n;vq=qq-sq*sq/n
 with np.errstate(divide='ignore',invalid='ignore'):
  ic=np.divide(yp-sy*sp/n,np.sqrt(np.maximum(vy*vp,0)),out=np.full_like(vy,np.nan),where=(vy>0)&(vp>0));iq=np.divide(yq-sy*sq/n,np.sqrt(np.maximum(vy*vq,0)),out=np.full_like(vy,np.nan),where=(vy>0)&(vq>0));dr=np.divide(d,vy,out=np.full_like(vy,np.nan),where=vy>0)
  return np.column_stack([dr,ic-iq,ic,iq])
def cell(day,y,p,q,block):
 days,ix=np.unique(day,return_inverse=True);m=moments(y,p,q);a=np.column_stack([np.bincount(ix,weights=m[:,j],minlength=len(days)) for j in range(m.shape[1])]);point=metric(a.sum(0)[None])[0];draw=np.concatenate([metric(x) for x in weighted_bootstrap(a,5,block)]);ci=np.nanquantile(draw,[.025,.975],axis=0)
 return dict(n=len(y),days=len(days),delta_r2=point[0],delta_r2_lo=ci[0,0],delta_r2_hi=ci[1,0],delta_ic=point[1],delta_ic_lo=ci[0,1],delta_ic_hi=ci[1,1],ic_full=point[2],ic_drop=point[3],bootstrap=9999,block=block,small_sample=len(y)<1000,valid_r2_draws=int(np.isfinite(draw[:,0]).sum()),valid_ic_draws=int(np.isfinite(draw[:,1]).sum()))
def main():
 k=int(sys.argv[1]) if len(sys.argv)>1 else int(os.environ['SLURM_ARRAY_TASK_ID']);period=(['ALL']+list(PERIODS))[k] if k<6 else MONTHS[k-6];block=7 if k<6 else 3
 if (OUT/'checks'/f'eval_done_{period}.json').exists():print('SKIP_COMPLETE_EVAL',period,flush=True);return
 lo,hi=(('2021-01-01','2026-01-01') if period=='ALL' else PERIODS[period]) if k<6 else (period+'-01',str((pd.Period(period,'M')+1).start_time.date()))
 frames=[]
 for month in MONTHS:
  if month+'-31'<lo or month+'-01'>=hi:continue
  p=pd.read_parquet(OUT/'tasks'/f'{predtag(month)}_predictions.parquet');p=p[(p.day.astype(str)>=lo)&(p.day.astype(str)<hi)];frames.append(p)
 df=pd.concat(frames,ignore_index=True);day=df.day.astype(str).to_numpy();rows=[];directions=[];direction_spreads=[]
 for h in [5,1]:
  for scale in ['norm','bps']:
   for leg in ['cs','cp','diff','sum']:
    target=f'Y_{leg}_{scale}';prefix=f'h{h}_{target}';y=df[prefix+'_actual'].to_numpy();p=df[prefix+'_OLS'].to_numpy();q=df[prefix+'_OLS_noFUND'].to_numpy()
    for subset in ['ALL','near30','high_fund','intersection']:
     m=np.ones(len(df),bool) if subset=='ALL' else ((df.near30&df.high_fund).to_numpy() if subset=='intersection' else df[subset].to_numpy(bool))
     if m.sum()>2:rows.append(dict(period=period,h=h,target=target,model='OLS',drop='FUND',subset=subset,**cell(day[m],y[m],p[m],q[m],block)))
     else:rows.append(dict(period=period,h=h,target=target,model='OLS',drop='FUND',subset=subset,n=int(m.sum()),days=len(np.unique(day[m])),delta_r2=np.nan,delta_r2_lo=np.nan,delta_r2_hi=np.nan,delta_ic=np.nan,delta_ic_lo=np.nan,delta_ic_hi=np.nan,ic_full=np.nan,ic_drop=np.nan,bootstrap=9999,block=block,small_sample=True,valid_r2_draws=0,valid_ic_draws=0))
    if h==5 and leg in ['cs','cp']:
     full=df[prefix+'_TREE'].to_numpy()
     for group in GROUPS:
      rows.append(dict(period=period,h=h,target=target,model='TREE',drop=group,subset='ALL',**cell(day,y,full,df[prefix+'_TREE_no'+group].to_numpy(),block)))
    if h==5 and scale=='bps':
     days0,ix0=np.unique(day,return_inverse=True);low=(df.fund_tertile.to_numpy()==0);high=(df.fund_tertile.to_numpy()==2)
     if low.any() and high.any():
      arr=np.column_stack([np.bincount(ix0,weights=v,minlength=len(days0)) for v in [low.astype(float),y*low,high.astype(float),y*high]]);draws=np.concatenate([v[:,3]/v[:,2]-v[:,1]/v[:,0] for v in weighted_bootstrap(arr,5,block)]);interval=np.nanquantile(draws,[.025,.975]);value=y[high].mean()-y[low].mean();valid=int(np.isfinite(draws).sum())
     else:interval=[np.nan,np.nan];value=np.nan;valid=0
     direction_spreads.append(dict(period=period,target=target,high_minus_low=value,lo=interval[0],hi=interval[1],n_low=low.sum(),n_high=high.sum(),bootstrap=9999,block=block,valid_draws=valid))
     for tertile in [0,1,2]:
      m=df.fund_tertile.to_numpy()==tertile
      if m.any():
       dd,ix=np.unique(day[m],return_inverse=True);a=np.column_stack([np.bincount(ix,minlength=len(dd)),np.bincount(ix,weights=y[m],minlength=len(dd))]);draw=np.concatenate([x[:,1]/x[:,0] for x in weighted_bootstrap(a,5,block)]);ci=np.quantile(draw,[.025,.975]);value=y[m].mean()
      else:ci=[np.nan,np.nan];value=np.nan
      directions.append(dict(period=period,target=target,tertile=tertile,n=m.sum(),mean=value,lo=ci[0],hi=ci[1],bootstrap=9999))
 pd.DataFrame(rows).to_csv(OUT/'tasks'/f'eval_{period}.csv',index=False);pd.DataFrame(directions).to_csv(OUT/'tasks'/f'direction_{period}.csv',index=False)
 pd.DataFrame(direction_spreads).to_csv(OUT/'tasks'/f'direction_spread_{period}.csv',index=False)
 write_json(OUT/'checks'/f'eval_done_{period}.json',dict(period=period,completed=True))
 print('EVAL_DONE',period,len(rows),flush=True)
if __name__=='__main__':main()
