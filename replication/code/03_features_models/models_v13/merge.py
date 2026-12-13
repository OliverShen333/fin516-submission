# Resolve all research inputs and outputs through the public configuration.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
from common import *
import resource
def main():
 tb=RESULT/'tables';month=pd.concat([pd.read_csv(OUT/'eval'/f'month_{m}.csv') for m in MONTHS],ignore_index=True);period=pd.concat([pd.read_csv(p) for p in sorted((OUT/'eval').glob('period_*.csv'))],ignore_index=True)
 assert month.month.nunique()==60;assert period.period.nunique()==6
 for name,df in [('monthly_metrics',month),('period_metrics',period)]:
  path=tb/(name+'.csv');assert not path.exists();write_csv(df,path,index=False)
 comparison=[]
 for (h,scale,scheme,model),d in period[period.period=='ALL'].groupby(['horizon','scale','scheme','model']):
  row=dict(horizon=h,scale=scale,scheme=scheme,model=model,cells=len(d))
  for metric in ['ic','r2_centered']:
   row[metric+'_positive_ci_cells']=int((d['delta_'+metric+'_lo']>0).sum())
   row[metric+'_negative_ci_cells']=int((d['delta_'+metric+'_hi']<0).sum())
   row[metric+'_min_delta']=float(d['delta_'+metric].min())
   row[metric+'_max_delta']=float(d['delta_'+metric].max())
  comparison.append(row)
 write_csv(pd.DataFrame(comparison),tb/'model_comparison_summary.csv',index=False)
 trials=pd.concat([pd.read_csv(task_file(m,'trials.csv')) for m in MONTHS],ignore_index=True);write_csv(trials,tb/'hyperparameter_trials.csv',index=False)
 imp=pd.concat([pd.read_csv(task_file(m,'importance.csv')) for m in MONTHS],ignore_index=True);write_csv(imp,tb/'permutation_importance.csv',index=False)
 abl=pd.concat([pd.read_csv(task_file(m,'ablation.csv')) for m in MONTHS],ignore_index=True);write_csv(abl,tb/'linear_ablation.csv',index=False)
 parity=[];leak=[];times=[];diff=[];event_checks=[]
 frozen=json.loads((RESULT/'features_pruned.json').read_text());F=set(frozen['features'])
 for m in MONTHS:
  ids1=pd.read_parquet(task_file(m,'h1.parquet'),columns=['event_id']).event_id;ids5=pd.read_parquet(task_file(m,'h5.parquet'),columns=['event_id']).event_id;event_checks.append({'month':m,'n_h1':len(ids1),'n_h5':len(ids5),'same_ordered_events':ids1.equals(ids5)})
  parity+=json.loads(month_check(m,'parity.json').read_text());leak+=json.loads(month_check(m,'leakage.json').read_text());t=json.loads(timing_file(m).read_text());t['month']=m;times.append(t);R=set(t['rolling_features']);diff.append({'month':m,'jaccard':t['jaccard'],'frozen_n':len(F),'rolling_n':len(R),'added':'|'.join(sorted(R-F)),'removed':'|'.join(sorted(F-R))})
 write_csv(pd.DataFrame(parity),tb/'m0_parity.csv',index=False);write_csv(pd.DataFrame(leak),tb/'leakage.csv',index=False);write_csv(pd.DataFrame(times),tb/'timings.csv',index=False);write_csv(pd.DataFrame(diff),tb/'feature_set_differences.csv',index=False)
 write_csv(pd.DataFrame(event_checks),tb/'same_events_across_h.csv',index=False)
 clusters=[]
 for scale,v in frozen['rule_A'].items():
  for i,c in enumerate(v['clusters']):clusters.append({'scale':scale,'cluster':i,'members':'|'.join(c['members']),'representative':c['representative'],'n_members':len(c['members']),'min_abs_pair_correlation':c['min_abs_pair_correlation']})
 write_csv(pd.DataFrame(clusters),tb/'correlation_clusters.csv',index=False)
 write_csv(pd.read_csv(OUT/'selection'/'frozen_groups.csv'),tb/'frozen_group_decisions.csv',index=False)
 rows=[];curves=[]
 keys=['horizon','driver','role','scale','scheme','model']
 for key,df in month.groupby(keys):
  for metric in ['ic','rank_ic','delta_ic','delta_r2_centered']:
   for p,d in df.groupby('period'):
    d=d.sort_values('month').copy();v=d[metric].to_numpy();valid=(d.n>=1000).to_numpy()&np.isfinite(v);v=np.where(valid,v,np.nan);idx=np.array([pd.Period(m,'M').ordinal for m in d.month]);ok=np.isfinite(v);n=int(ok.sum());mu=float(np.nanmean(v)) if n else np.nan;sd=float(np.nanstd(v,ddof=1)) if n>=2 else np.nan;within=float(np.mean(abs(v[ok]-mu)<=.05)) if n else np.nan;jumps=np.abs(np.diff(v));jumps=np.where(np.diff(idx)==1,jumps,np.nan);mx=float(np.nanmax(jumps)) if np.isfinite(jumps).any() else np.nan;trend=float(np.polyfit(idx[ok]-idx[ok].min(),v[ok],1)[0]*n) if n>=2 else np.nan
    grade='single' if p=='P1' else (np.nan if n<2 else ('volatile' if sd>.08 or mx>.15 else ('steady' if sd<=.04 and within>=.8 and (not np.isfinite(mx) or mx<=.10) else ('moderate' if sd<=.08 else 'volatile'))))
    rows.append(dict(zip(keys,key),metric=metric,period=p,mean=mu,std=sd,within_tolerance=within,max_adjacent_change=mx,slope_times_months=trend,drift=abs(trend)>.05,grade=grade,n_months=n))
    for j,(_,row) in enumerate(d.iterrows()):
     rolling=float(np.mean(v[j-2:j+1])) if j>=2 and idx[j]-idx[j-2]==2 and np.isfinite(v[j-2:j+1]).all() else np.nan
     curves.append(dict(zip(keys,key),metric=metric,period=p,month=row.month,value=row[metric],eligible=bool(valid[j]),rolling_3month=rolling))
 write_csv(pd.DataFrame(rows),tb/'stability.csv',index=False);write_csv(pd.DataFrame(curves),tb/'monthly_curves.csv',index=False)
 # Difference between feature-selection schemes, same held-out events.
 kp=['horizon','period','month','driver','role','scale','model'];ff=period[period.scheme=='frozen'];rr=period[period.scheme=='rolling'];dd=rr.merge(ff,on=kp,suffixes=('_rolling','_frozen'))
 for met in ['ic','r2_centered']:dd[met+'_rolling_minus_frozen']=dd[met+'_rolling']-dd[met+'_frozen']
 write_csv(dd,tb/'reselection_result_differences.csv',index=False)
 manifest=json.loads((OUT/'checks'/'inputs_frozen.json').read_text());selection_pass=max(manifest['months'])<='2020-12';purge_pass=all(x['purge_s']>=3600 and x['inner_purge_s']>=3600 for x in leak);parity_pass=all(x['pass'] for x in parity)
 pilot=json.loads((OUT/'checks'/'pilot_acceptance.json').read_text());sel_fits=sum(json.loads(p.read_text())['fit_count'] for p in (OUT/'selection').glob('*.json'));candidate_count=int(trials.candidate_count.sum());fit_count=int(trials.fit_count.sum());summary={'validation_months':60,'frozen_features':len(F),'m0_parity_pass':parity_pass,'max_m0_ulp':max(x['max_ulp'] for x in parity),'max_m0_pre_serialization_abs':max(x['max_pre_serialization_abs'] for x in parity),'max_m0_pre_serialization_relative':max(x['max_pre_serialization_relative'] for x in parity),'selection_2020_only_pass':selection_pass,'selection_max_month':max(manifest['months']),'leakage_pass':purge_pass,'min_purge_s':min(x['purge_s'] for x in leak),'independent_metric_max_abs_error':max(x['max_abs_error'] for x in pilot['independent_checks']),'candidate_count':candidate_count,'model_fit_calls':fit_count,'selection_fit_calls_including_pilot':sel_fits,'monthly_rows':len(month),'period_rows':len(period),'wall_max_s':max(t['wall_s'] for t in times),'rss_max_mb':max(t['rss_mb'] for t in times)}
 summary.update({'max_m0_float64_reference_abs':max(x['max_float64_reference_abs'] for x in parity),'max_m0_float64_reference_relative':max(x['max_float64_reference_relative'] for x in parity)})
 summary['same_events_across_h_pass']=all(x['same_ordered_events'] for x in event_checks)
 write_json(RESULT/'acceptance.json',summary);write_csv(pd.DataFrame([summary]),tb/'acceptance_summary.csv',index=False)
 (RESULT/'ACCEPTANCE.md').write_text('# Model acceptance evidence\n\n```json\n'+json.dumps(summary,indent=2)+'\n```\n')
 print(json.dumps(summary,indent=1),flush=True)
if __name__=='__main__':main()
