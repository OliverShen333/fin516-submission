# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
from aggregate import *
import shutil
OLD=HOME/'results/2026-12-04_gross_vs_cost'
def main():
 tables=RES/'tables';checks=RES/'checks';summaries=[];costs=[];pairs=[]
 for h in [1,5]:
  for m in ['O23','T23']:
   for L in [0,1,2]:
    tag=f'h{h}_{m}_L{L}'
    for kind,dest in [('summary',summaries),('cost',costs),('paired',pairs)]:dest.append(pd.read_csv(tables/'parts'/f'{tag}_{kind}.csv',dtype={'theta':str,'group':str}))
 s=pd.concat(summaries,ignore_index=True);c=pd.concat(costs,ignore_index=True);p=pd.concat(pairs,ignore_index=True)
 csv(s,tables/'summary.csv');csv(c,tables/'above_cost.csv');csv(p,tables/'delay_vs_x0_paired.csv')
 old=pd.read_csv(OLD/'tables/summary.csv',dtype={'theta':str,'group':str});oldc=pd.read_csv(OLD/'tables/above_cost.csv',dtype={'theta':str,'group':str})
 csv(old,tables/'legacy_summary_original.csv');csv(oldc,tables/'legacy_above_cost_original.csv');csv(pd.concat([s.assign(generation='final23_delay'),old.assign(generation='legacy_36_32')],ignore_index=True),tables/'all_generations_summary.csv')
 comparisons=[]
 for new,legacy in [('O23','M0'),('T23','M6')]:
  a=s[s.base_model==new];b=old[old.model==legacy];keys=['h','measure','group_type','group','theta']
  z=a.merge(b,on=keys,suffixes=('_new','_legacy'),validate='many_to_one')
  for field in ['mean_g','median_g','positive_share','n','events_per_day','share_events','breakeven_per_fill_bp']:z['delta_'+field]=z[field+'_new']-z[field+'_legacy']
  comparisons.append(z)
 csv(pd.concat(comparisons,ignore_index=True),tables/'legacy_side_by_side.csv')
 costcomparisons=[]
 for new,legacy in [('O23','M0'),('T23','M6')]:
  z=c[c.base_model==new].merge(oldc[oldc.model==legacy],on=['h','measure','group_type','group','theta','cost_bp'],suffixes=('_new','_legacy'),validate='many_to_one')
  z['delta_above_cost_share']=z.above_cost_share_new-z.above_cost_share_legacy
  costcomparisons.append(z)
 csv(pd.concat(costcomparisons,ignore_index=True),tables/'legacy_above_cost_side_by_side.csv')
 csv(s[(s.measure=='L1')&(s.group_type=='all')],tables/'headline_L1.csv')
 csv(c[(c.measure=='L1')&(c.group_type=='all')],tables/'headline_cost_L1.csv')
 csv(p[(p.L==1)&(p.group_type=='all')],tables/'headline_pair_L1.csv')
 csv(c[c.n>=1000],tables/'n1000_cost_comparison.csv')
 ec=[]
 for h in [1,5]:
  for model in ['O23','T23']:
   z=s[(s.h==h)&(s.L==1)&(s.model==model+'_delay')&(s.group_type=='all')&(s.n>=1000)]
   for cost in COSTS:ec.append(dict(h=h,model=model,cost_bp=cost,threshold_cells=int((z.mean_g>cost).sum())))
 csv(pd.DataFrame(ec),tables/'mean_exceedance_counts.csv')
 csv(s[s.group_type.isin(['period','fee_segment'])],tables/'period_means.csv')
 scenarios=pd.read_csv(OLD/'tables/cost_scenarios.csv')
 scenarios.loc[scenarios.scenario=='VIP9_outside','coverage']='2021-01 to 2022-07-08 14:00 UTC, and 2023-03-22 to 2023-06-01; early continuity conditional; later VIP perpetual UNKNOWN; numeric intervals from binance_fees/scenarios.md'
 scenarios['confidence_detail']=scenarios.scenario.map({'retail_outside':'Before 2021-12-21 06:00 UTC: spot low, perpetual high, continuity conditional; later complete intervals high.','VIP9_outside':'Before 2021-12-21 06:00 UTC: spot low, perpetual high, continuity conditional; later complete intervals high.','retail_zero':'Spot and perpetual high over the exact zero-fee window.','VIP9_zero':'Spot and perpetual high over the exact zero-fee window.'})
 csv(scenarios,tables/'cost_scenarios.csv')
 pm=s[s.group_type.isin(['period','fee_segment'])].copy()
 oldpm=pd.read_csv(OLD/'tables/period_cost_side_by_side.csv',dtype={'group':str});meta=oldpm[['group_type','group','retail_dated_cost_bp','VIP9_dated_cost_bp']].drop_duplicates()
 pm=pm.merge(meta,on=['group_type','group'],validate='many_to_one')
 pm['VIP9_dated_cost_bp']=pm.group.map({'P0':'11.4 (early continuity conditional)','P1':'mixed: 11.4 for first 14h, then 3.4','P2a':'11.4 until 2023-06-01; then UNKNOWN','P2b':'UNKNOWN','P2c':'UNKNOWN','early_conditional':'11.4 (conditional)','pre_zero_documented':'11.4','zero_fee':'3.4','post_zero_documented':'11.4','later_unknown':'UNKNOWN'})
 csv(pm,tables/'period_cost_side_by_side.csv')
 # Explicit event rows are retained on scratch and never replaced with selected-only data.
 ev=pd.concat([pd.read_parquet(OUT/'monthly'/f'{m}.parquet') for m in MONTHS],ignore_index=True)
 d=ev[ev.h==5];dqs=[];dcs=[];refs=[]
 for label,z in [('all',d)]+[(str(y),d[d.month.str.startswith(str(y))]) for y in range(2021,2026)]:
  D=z.D.to_numpy();r=dict(year=label,n=len(D),mean_D=D.mean())
  for q in [0,.1,.25,.5,.75,.9,.95,.99,1]:r['D_q'+str(int(q*100))]=np.quantile(D,q)
  dqs.append(r)
 for kind,label,mask in groups(d):
  dd=d.loc[mask,'D'].to_numpy()
  if not len(dd):continue
  for cost in COSTS:dcs.append(dict(group_type=kind,group=label,n=len(dd),cost_bp=cost,D_ge_cost_n=int((dd>=cost).sum()),D_ge_cost_share=float(np.mean(dd>=cost))))
 for h in [1,5]:
  sub=ev[ev.h==h]
  for measure in ['target','L0','L1','L2']:
   for kind,label,mask in groups(sub):
    z=sub[mask];v=z['g_'+measure].to_numpy();ok=np.isfinite(v);v=v[ok]
    if not len(v):continue
    topn=math.ceil(.1*len(v));top=np.sort(v)[-topn:]
    refs.append(dict(h=h,measure=measure,group_type=kind,group=label,n=len(v),top10_n=topn,top10_mean=float(top.mean()),top10_min=float(top.min()),g_gt_D_share=float(np.mean(v>z.D.to_numpy()[ok])),mean_g=float(v.mean())))
 csv(pd.DataFrame(dqs),tables/'D_quantiles.csv');csv(pd.DataFrame(dcs),tables/'D_above_cost.csv');csv(pd.DataFrame(refs),tables/'oracle_and_overshoot.csv')
 olddq=pd.read_csv(OLD/'tables/D_quantiles.csv',dtype={'year':str});newdq=pd.DataFrame(dqs)
 dz=newdq.merge(olddq,on='year',suffixes=('_new','_legacy'),validate='one_to_one')
 for col in [x for x in newdq if x!='year']:dz['delta_'+col]=dz[col+'_new']-dz[col+'_legacy']
 csv(dz,tables/'legacy_D_quantiles_side_by_side.csv')
 olddc=pd.read_csv(OLD/'tables/D_above_cost.csv',dtype={'group':str})
 dz=pd.DataFrame(dcs).merge(olddc,on=['group_type','group','cost_bp'],suffixes=('_new','_legacy'),validate='one_to_one');dz['delta_D_ge_cost_share']=dz.D_ge_cost_share_new-dz.D_ge_cost_share_legacy
 csv(dz,tables/'legacy_D_above_cost_side_by_side.csv')
 oldref=pd.read_csv(OLD/'tables/oracle_and_overshoot.csv',dtype={'group':str})
 oz=pd.DataFrame(refs).merge(oldref,on=['h','measure','group_type','group'],suffixes=('_new','_legacy'),validate='one_to_one')
 oz['delta_top10_mean']=oz.top10_mean_new-oz.top10_mean_legacy;oz['delta_g_gt_D_share']=oz.g_gt_D_share_new-oz.g_gt_D_share_legacy
 csv(oz,tables/'legacy_oracle_side_by_side.csv')
 audit=[]
 for model,theta in [('O23','all'),('T23','1')]:
  vals=[]
  for row in d.itertuples(index=False):
   v=float(row.g_L1);x=float(getattr(row,f'x_{model}_L1'))
   if math.isfinite(v) and (theta=='all' or x>=float(theta)):vals.append(v)
  vals.sort();n=len(vals);median=vals[n//2] if n%2 else (vals[n//2-1]+vals[n//2])/2
  rr=s[(s.h==5)&(s.model==model+'_delay')&(s.measure=='L1')&(s.group_type=='all')&(s.theta==theta)].iloc[0]
  for field,value in [('mean_g',math.fsum(vals)/n),('median_g',median),('positive_share',sum(x>0 for x in vals)/n),('n',n)]:
   err=abs(float(rr[field])-value);audit.append(dict(model=model,theta=theta,metric=field,naive=value,reported=float(rr[field]),error=err,passed=err<1e-9));assert err<1e-9
 csv(pd.DataFrame(audit),checks/'independent_two_cells.csv')
 sign_checks=[]
 for sign,se,pe,sx,px in [(1,100.,100.,100.01,99.99),(-1,100.,100.,99.99,100.01)]:
  actual=sign*((sx-se)/se-(px-pe)/pe)*1e4;expected=2.
  sign_checks.append(dict(sign=sign,S_entry=se,P_entry=pe,S_exit=sx,P_exit=px,manual_bp=expected,computed_bp=actual,error=abs(actual-expected),passed=abs(actual-expected)<1e-9))
 csv(pd.DataFrame(sign_checks),checks/'sign_hand_checks.csv')
 qc=[];counts=[];examples=[];manifest=[];leaks=[];trials=[];timings=[]
 for m in [f'{y}-{n:02d}' for y in range(2020,2026) for n in range(1,13)]:
  a=json.loads((OUT/'checks'/f'build_{m}.json').read_text());qc+=a['checks'];counts+=a['counts'];examples+=a['examples'];manifest+=a['price_paths']
  b=json.loads((OUT/'checks'/f'inputs_build_{m}.json').read_text());manifest+=b['paths']
 for m in MONTHS:
  a=json.loads((OUT/'checks'/f'{m}_fit.json').read_text());qc+=a['checks'];leaks+=a['leakage'];manifest+=a['inputs']+a['reference_paths']+a['old_paths']
  trials.append(pd.read_csv(OUT/'checks'/f'{m}_trials.csv'));timings.append(json.loads((OUT/'timing'/f'{m}.json').read_text()))
 qc=pd.DataFrame(qc);csv(qc,checks/'numerical_acceptance.csv');csv(pd.DataFrame(counts),tables/'target_missing_by_month.csv');csv(pd.DataFrame(examples),checks/'price_examples.csv');csv(pd.DataFrame(leaks),checks/'leakage.csv');csv(pd.concat(trials,ignore_index=True),tables/'tree_trials.csv');csv(pd.DataFrame(timings),tables/'timings.csv')
 assert qc[qc.check!='L0_simple_target_original'].passed.all()
 assert min(x['purge_s'] for x in leaks)>=3600 and min(x['inner_purge_s'] for x in leaks)>=3600
 assert all(x['month'] not in x['inner_validation_months'] for x in leaks)
 assert not any('/2026-' in str(path) for path in manifest)
 (checks/'input_manifest.txt').write_text('\n'.join(sorted(set(manifest)))+'\n')
 tt=pd.concat(trials,ignore_index=True);assert (tt.stage=='candidate').sum()==4320 and (tt.stage=='final').sum()==720
 cs=pd.DataFrame(counts);assert (cs.valid+cs.no_entry+cs.boundary==cs.n).all()
 latency=[]
 for h in [1,5]:
  for L in [0,1,2]:
   z=ev[ev.h==h];base=len(z);observed=int(np.isfinite(z[f'g_L{L}']).sum());source=cs[(cs.month>='2021-01')&(cs.h==h)&(cs.L==L)]
   actual=s[(s.h==h)&(s.L==L)&(s.group_type=='all')&(s.theta=='all')]
   passed=bool(observed==int(source.valid.sum()) and (actual.n==observed).all() and base==int(source.n.sum()))
   assert passed
   latency.append(dict(h=h,L=L,n_events=base,n_observed=observed,no_entry=int(source.no_entry.sum()),boundary=int(source.boundary.sum()),source_count=int(source.valid.sum()),summary_models=len(actual),passed=passed))
 csv(pd.DataFrame(latency),checks/'latency_counts.csv')
 # The same validation IDs support both selectors and the historical paired comparison.
 common=[]
 for h in [1,5]:
  z=ev[ev.h==h];mask=np.isfinite(z.g_L0)&np.isfinite(z.g_L1)&np.isfinite(z.g_L2)
  for L in [0,1,2]:
   for model in ['O23','T23']:
    for src in ['delay','x0']:
     x=z[f'x_{model}_L{L}' if src=='delay' else f'x_{model}_x0'].to_numpy();g=z[f'g_L{L}'].to_numpy()
     for th in THETA:
      select=mask&(x>=th);v=g[select];common.append(dict(h=h,L=L,model=model,selection=src,theta='all' if th==-np.inf else str(th),n_common=int(mask.sum()),n=len(v),mean_g=float(v.mean()) if len(v) else np.nan))
 csv(pd.DataFrame(common),tables/'common_L012_events.csv')
 definition_stats={}
 for mo in MONTHS:
  cache=pd.read_parquet(OUT/'cache'/f'{mo}.parquet')
  for h in [1,5]:
   for L in [0,1,2]:
    for leg in ['cs','cp','sum']:
     legs=['cs','cp'] if leg=='sum' else [leg]
     lv=sum(cache[f'y_{L}_{h}_{item}'].to_numpy() for item in legs);sv=sum(cache[f's_{L}_{h}_{item}'].to_numpy() for item in legs);ok=np.isfinite(lv)&np.isfinite(sv);delta=sv[ok]-lv[ok]
     r=definition_stats.setdefault((h,L,leg),dict(n=0,log_sum=0.,simple_sum=0.,difference_sum=0.,abs_difference_sum=0.,max_abs_difference=0.))
     r['n']+=int(ok.sum());r['log_sum']+=float(lv[ok].sum());r['simple_sum']+=float(sv[ok].sum());r['difference_sum']+=float(delta.sum());r['abs_difference_sum']+=float(abs(delta).sum());r['max_abs_difference']=max(r['max_abs_difference'],float(abs(delta).max(initial=0)))
 dr=[]
 for (h,L,leg),r in definition_stats.items():dr.append(dict(h=h,L=L,leg=leg,n=r['n'],mean_log=r['log_sum']/r['n'],mean_simple=r['simple_sum']/r['n'],mean_difference=r['difference_sum']/r['n'],mean_abs_difference=r['abs_difference_sum']/r['n'],max_abs_difference=r['max_abs_difference']))
 csv(pd.DataFrame(dr),tables/'return_definition_difference.csv')
 meta=dict(validation_months=60,events_per_h=len(d),OLS_final=720,tree_candidates=4320,tree_final=720,warm_start_fit_calls=int(tt.loc[tt.stage=='candidate','fit_calls'].sum()),raw_simple_target_failed=int((~qc[qc.check=='L0_simple_target_original'].passed).sum()),O23_L0_max_error=float(qc[qc.check=='O23_L0_prediction'].max_abs_error.max()),log_target_max_error=float(qc[qc.check=='L0_log_target'].max_abs_error.max()),simple_target_max_error=float(qc[qc.check=='L0_simple_target_original'].max_abs_error.max()),conversion_max_error=float(qc[qc.check=='simple_log_conversion'].max_abs_error.max()),independent_max_error=max(a['error'] for a in audit),sign_max_error=max(a['error'] for a in sign_checks),min_outer_purge=min(a['purge_s'] for a in leaks),min_inner_purge=min(a['inner_purge_s'] for a in leaks),no_2026=True,bytes_scratch=sum(path.stat().st_size for path in OUT.rglob('*') if path.is_file()),mean_exceeds_cost_main=int(c[(c.h==5)&(c.measure=='L1')&(c.group_type=='all')].mean_exceeds_cost_n1000.sum()))
 with (checks/'acceptance.json').open('x') as f:json.dump(meta,f,indent=2)
 csv(pd.DataFrame([meta]),tables/'acceptance_numbers.csv');print(json.dumps(meta,indent=2),flush=True)
if __name__=='__main__':main()
