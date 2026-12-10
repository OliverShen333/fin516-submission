# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
from pathlib import Path
import os,sys,json,time,math
import numpy as np
import pandas as pd
from reference_gross import groups,THETA,COSTS
HOME=Path(_fin_config.resolve('repo', ''))
RES=HOME/'results/2026-12-05_delay23';OUT=Path(_fin_config.resolve('data', 'derived/signal_dataset_v1/wf_v24_delay23'))
MONTHS=[f'{y}-{m:02d}' for y in range(2021,2026) for m in range(1,13)]
SEED=20262405
def csv(df,p):
 p=Path(p);p.parent.mkdir(exist_ok=True,parents=True)
 with p.open('x') as f:df.to_csv(f,index=False)
def sims(daily):
 nd=len(daily);b=min(7,nd);nb=math.ceil(nd/b);rem=nd-(nb-1)*b
 rng=np.random.default_rng(SEED);prefix=np.vstack([np.zeros((1,daily.shape[1])),daily.cumsum(0)])
 full=prefix[b:]-prefix[:-b];tail=prefix[rem:]-prefix[:-rem];out=np.empty((9999,daily.shape[1]))
 for a in range(0,9999,128):
  z=min(128,9999-a);starts=rng.integers(0,nd-b+1,size=(z,nb));out[a:a+z]=full[starts[:,:-1]].sum(1)+tail[starts[:,-1]]
 out=out.reshape(9999,8,7)
 with np.errstate(divide='ignore',invalid='ignore'):return out[:,:,1:]/out[:,:,:1]
def main(k,pilot=False):
 t0=time.perf_counter();h=[1,5][k//6];model=['O23','T23'][(k//3)%2];L=k%3;tag=('pilot_' if pilot else '')+f'h{h}_{model}_L{L}'
 cols=['event_id','month','day','start','sign','driver','D','h',f'g_L{L}',f'no_entry_L{L}',f'boundary_L{L}',f'x_{model}_L{L}',f'x_{model}_x0']
 paths=[OUT/('pilot' if pilot else 'monthly')/f'{mo}.parquet' for mo in (MONTHS[:1] if pilot else MONTHS)]
 df=pd.concat([pd.read_parquet(p,columns=cols,filters=[('h','==',h)]) for p in paths],ignore_index=True)
 summary=[];cost=[];paired=[];daily_dir=OUT/'daily';daily_dir.mkdir(exist_ok=True)
 for kind,label,mask in groups(df):
  d=df[mask];base_n=len(d)
  if not base_n:continue
  days=sorted(d.day.astype(str).unique());nd=len(days);di=pd.Categorical(d.day.astype(str),categories=days).codes
  g=d[f'g_L{L}'].to_numpy(float);ok=np.isfinite(g);preds=[];summaries=[]
  for source in ['delay','x0']:
   x=d[f'x_{model}_L{L}' if source=='delay' else f'x_{model}_x0'].to_numpy();daily=np.zeros((nd,8,7));raw=[]
   for j,th in enumerate(THETA):
    selected=x>=th;z=selected&ok;v=g[z];n=len(v);daily[:,j,0]=np.bincount(di[z],minlength=nd);daily[:,j,1]=np.bincount(di[z],weights=v,minlength=nd);daily[:,j,2]=np.bincount(di[z],weights=v>0,minlength=nd)
    for ci,c in enumerate(COSTS):daily[:,j,3+ci]=np.bincount(di[z],weights=v>c,minlength=nd)
    raw.append((selected,z,v,n))
   estimates=sims(daily.reshape(nd,-1));preds.append(estimates[:,:,0]);ci=np.nanquantile(estimates,[.025,.975],axis=0);sr=[]
   if kind=='all':np.savez_compressed(daily_dir/f'{tag}_{source}.npz',days=np.array(days),daily=daily)
   for j,th in enumerate(THETA):
    selected,z,v,n=raw[j];mean=float(v.mean()) if n else np.nan
    fields=dict(h=h,model=model+'_'+source,base_model=model,selection=source,L=L,measure=f'L{L}',group_type=kind,group=label,theta='all' if j==0 else str(th),theta_bp=th,n=n,n_selected=int(selected.sum()),n_group=base_n,n_days=nd,events_per_day=n/nd,share_events=n/base_n,share_selected=float(selected.mean()),mean_g=mean,median_g=float(np.median(v)) if n else np.nan,positive_share=float(np.mean(v>0)) if n else np.nan,mean_ci_lo=ci[0,j,0],mean_ci_hi=ci[1,j,0],breakeven_per_fill_bp=mean/4,unavailable_share=float(np.mean(~ok[selected])) if selected.any() else np.nan,no_entry_share=float(d.loc[selected,f'no_entry_L{L}'].mean()) if selected.any() else np.nan,boundary_share=float(d.loc[selected,f'boundary_L{L}'].mean()) if selected.any() else np.nan,block_days=min(7,nd),bootstrap_reps=9999,bootstrap_valid_reps=int(np.isfinite(estimates[:,j,0]).sum()),bootstrap_seed=SEED)
    summary.append(fields);sr.append(fields)
    for ii,c in enumerate(COSTS):cost.append({**fields,'cost_bp':c,'above_cost_share':float(np.mean(v>c)) if n else np.nan,'above_cost_ci_lo':ci[0,j,ii+2],'above_cost_ci_hi':ci[1,j,ii+2],'mean_exceeds_cost_n1000':bool(n>=1000 and mean>c)})
   summaries.append(sr)
  assert np.array_equal(preds[0][:,0],preds[1][:,0],equal_nan=True),'all-events selectors must match'
  delta=preds[0]-preds[1];ci=np.nanquantile(delta,[.025,.975],axis=0)
  for j,th in enumerate(THETA):
   a,b=summaries[0][j],summaries[1][j]
   paired.append(dict(h=h,base_model=model,L=L,group_type=kind,group=label,theta=a['theta'],theta_bp=th,n_delay=a['n'],n_x0=b['n'],mean_delay=a['mean_g'],mean_x0=b['mean_g'],delta_mean=a['mean_g']-b['mean_g'],delta_ci_lo=ci[0,j],delta_ci_hi=ci[1,j],bootstrap_seed=SEED,bootstrap_reps=9999,bootstrap_valid_reps=int(np.isfinite(delta[:,j]).sum()),comparison='same_event_universe_different_selection'))
 csv(pd.DataFrame(summary),RES/'tables/parts'/f'{tag}_summary.csv');csv(pd.DataFrame(cost),RES/'tables/parts'/f'{tag}_cost.csv');csv(pd.DataFrame(paired),RES/'tables/parts'/f'{tag}_paired.csv')
 print('AGG',tag,len(summary),round(time.perf_counter()-t0,1),flush=True)
if __name__=='__main__':main(int(sys.argv[1]) if len(sys.argv)>1 else int(os.environ['SLURM_ARRAY_TASK_ID']),os.environ.get('D23_PILOT')=='1')
