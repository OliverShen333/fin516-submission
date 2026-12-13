# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
from common import *
import resource
def main():
 tb=RESULT/'tables';ev=OUT/'eval';t0=time.perf_counter()
 month=pd.concat([pd.read_csv(ev/f'month_{m}.csv') for m in MONTHS],ignore_index=True)
 datasets={'monthly_metrics':month}
 for kind in ['period','dbin','legs']:datasets[kind+'_metrics']=pd.concat([pd.read_csv(p) for p in sorted(ev.glob(kind+'_*.csv'))],ignore_index=True)
 for name,df in datasets.items():
  path=tb/(name+'.csv');assert not path.exists();write_csv(df,path,index=False)
 head=datasets['period_metrics'];head=head[(head.period=='ALL')&(head.driver=='combined')]
 cols=['horizon','scale','role','model','n','ic','ic_lo','ic_hi','rank_ic','r2_centered','r2_centered_lo','r2_centered_hi','quintile_spread','hit_rate']
 for prefix in ['delta_','vsM6_','vsMLP_','vsT23old_','vsT23_']:
  for metric in ['ic','r2_centered']:cols += [prefix+metric,prefix+metric+'_lo',prefix+metric+'_hi']
 write_csv(head[cols],tb/'headline_summary.csv',index=False)
 loss=[]
 for model,old,prefix in [('O23','M0','delta_'),('T23legacy','M6','vsM6_'),('N23','MLP','vsMLP_')]:
  for _,r in head[head.model==model].iterrows():
   a={c:r[c] for c in ['horizon','scale','role','model','n','ic','r2_centered']};a['baseline']=old
   for metric in ['ic','r2_centered']:
    for suffix in ['','_lo','_hi']:a['delta_'+metric+suffix]=r[prefix+metric+suffix]
   loss.append(a)
 write_csv(pd.DataFrame(loss),tb/'feature_loss_summary.csv',index=False)
 relative=[]
 for model,old,prefix in [('MLP','M6','vsM6_'),('N23','T23legacy','vsT23legacy_'),('N23','T23old','vsT23old_'),('N23','T23','vsT23_'),('T23','T23old','vsT23old_')]:
  for _,r in head[head.model==model].iterrows():
   a={c:r[c] for c in ['horizon','scale','role','model','n']};a['baseline']=old
   for metric in ['ic','r2_centered']:
    for suffix in ['','_lo','_hi']:a['delta_'+metric+suffix]=r[prefix+metric+suffix]
   relative.append(a)
 write_csv(pd.DataFrame(relative),tb/'relative_model_levels.csv',index=False)
 rec=[]
 for kind in ['period','monthly']:
  new=datasets[kind+'_metrics'];keys=['horizon','period','month','driver','role','scale','model']
  for label,oldfile in [('M0M6',OLD/'tables'/f'{kind}_metrics.csv'),('MLP',HOME/'results/2026-12-04_mlp/tables'/f'{kind}_metrics_mlp.csv')]:
   old=pd.read_csv(oldfile)
   if 'scheme' in old:old=old[old.scheme=='frozen']
   ms=['M0','M6'] if label=='M0M6' else ['MLP']
   for model in ms:
    j=new[new.model==model].merge(old[old.model==model],on=keys,suffixes=('_new','_old'),validate='one_to_one')
    for metric in ['ic','rank_ic','r2_centered']:
     err=float(abs(j[metric+'_new']-j[metric+'_old']).max());rec.append(dict(table=kind,model=model,metric=metric,cells=len(j),max_abs_diff=err,threshold=1e-6,passed=err<1e-6))
 write_csv(pd.DataFrame(rec),tb/'reconciliation.csv',index=False)
 trials=pd.concat([pd.read_csv(OUT/'tasks'/f'{m}_tree_trials.csv') for m in MONTHS],ignore_index=True)
 final=trials.grid=='final';expanded=trials.model=='T23'
 trials['upper_leaf_boundary']=np.where(final,trials.leaves==np.where(expanded,64,16),False)
 trials['lower_leaf_boundary']=np.where(final,trials.leaves==8,False)
 trials['upper_depth_boundary']=final&expanded&(trials.depth==8)
 trials['lower_depth_boundary']=final&expanded&(trials.depth==4)
 trials['depth_fixed']=final&~expanded
 trials['selected_upper_boundary']=trials.upper_leaf_boundary|trials.upper_depth_boundary
 trials['structural_boundary']=trials.selected_upper_boundary|trials.lower_leaf_boundary|trials.lower_depth_boundary
 write_csv(trials,tb/'tree_trials.csv',index=False)
 logs=[];leaks=[];timings=[]
 for m in MONTHS:
  logs+=json.loads((OUT/'checks'/f'{m}_log.json').read_text())
  for typ in ['tree','mlp']:leaks+=json.loads((OUT/'checks'/f'{m}_{typ}_leakage.json').read_text())
  default_threads=json.loads((OUT/'timing'/f'{m}_mlp.json').read_text())['threads']
  for typ in ['trees','mlp']:
   t=json.loads((OUT/'timing'/f'{m}_{typ}.json').read_text());t.setdefault('threads',default_threads);timings.append(dict(kind=typ,**t))
 write_csv(pd.DataFrame(leaks),tb/'leakage.csv',index=False);write_csv(pd.DataFrame(timings),tb/'timing.csv',index=False)
 rows=[]
 for r in logs:
  for s in r['seeds']:rows.append(dict(month=r['month'],h=r['h'],scale=r['scale'],failed=r['failed'],**s))
 write_csv(pd.DataFrame(rows),tb/'training_log.csv',index=False)
 stability=[];curves=[];keys=['horizon','driver','role','scale','model']
 for key,df in month.groupby(keys):
  for metric in ['ic','rank_ic','delta_ic','vsM6_ic','vsMLP_ic','vsT23_ic']:
   for p,dd in df.groupby('period'):
    dd=dd.sort_values('month');v=dd[metric].to_numpy();valid=(dd.n>=1000).to_numpy()&np.isfinite(v);v=np.where(valid,v,np.nan);idx=np.array([pd.Period(mm,'M').ordinal for mm in dd.month]);ok=np.isfinite(v);n=int(ok.sum());mu=float(np.nanmean(v)) if n else np.nan;sd=float(np.nanstd(v,ddof=1)) if n>=2 else np.nan;within=float(np.mean(abs(v[ok]-mu)<=.05)) if n else np.nan;jumps=np.where(np.diff(idx)==1,np.abs(np.diff(v)),np.nan);mx=float(np.nanmax(jumps)) if np.isfinite(jumps).any() else np.nan;trend=float(np.polyfit(idx[ok]-idx[ok].min(),v[ok],1)[0]*n) if n>=2 else np.nan
    grade='single' if p=='P1' else ('insufficient' if n<2 else ('volatile' if sd>.08 or mx>.15 else ('steady' if sd<=.04 and within>=.8 and (not np.isfinite(mx) or mx<=.10) else 'moderate')))
    stability.append(dict(zip(keys,key),metric=metric,period=p,mean=mu,std=sd,within_tolerance=within,max_adjacent_change=mx,slope_times_months=trend,drift=abs(trend)>.05,grade=grade,n_months=n))
    for j,(_,r) in enumerate(dd.iterrows()):
     rolling=float(np.mean(v[j-2:j+1])) if j>=2 and idx[j]-idx[j-2]==2 and np.isfinite(v[j-2:j+1]).all() else np.nan
     curves.append(dict(zip(keys,key),metric=metric,period=p,month=r.month,value=r[metric],eligible=bool(valid[j]),rolling_3month=rolling))
 write_csv(pd.DataFrame(stability),tb/'stability.csv',index=False);write_csv(pd.DataFrame(curves),tb/'monthly_curves.csv',index=False)
 for scale in ['norm','bps']:write_csv(pd.read_csv(OUT/'selection'/f'arch_{scale}.csv'),tb/f'architecture_{scale}.csv',index=False)
 print('MERGED',time.perf_counter()-t0,flush=True)
if __name__=='__main__':main()
