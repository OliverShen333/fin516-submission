# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
from common import *
from scipy.stats import spearmanr
from aggregate import period_for
import subprocess
def main():
 tb=RESULT/'tables'
 pp=pd.concat([pd.read_csv(OUT/'tasks'/f'{predtag(m)}_permutation.csv') for m in MONTHS]);pp.to_csv(tb/'tree_permutation_repeats.csv',index=False);out=[]
 for (target,kind,unit),g in pp.groupby(['target','kind','unit']):
  by=g.groupby('month')[['delta_r2','delta_ic','sst']].mean();out.append(dict(target=target,kind=kind,unit=unit,delta_r2=np.average(by.delta_r2,weights=by.sst),delta_ic=by.delta_ic.mean(),monthly_min=by.delta_r2.min(),monthly_max=by.delta_r2.max(),monthly_median=by.delta_r2.median(),positive_months=int((by.delta_r2>0).sum()),months=len(by),repeat_sd=g.groupby('month').delta_r2.std().mean()))
 imp=pd.DataFrame(out);imp.to_csv(tb/'tree_importance.csv',index=False)
 ev=pd.concat([pd.read_csv(OUT/'tasks'/f'eval_{p}.csv') for p in ['ALL']+list(PERIODS)+MONTHS]);ev['family_comparisons']=len(ev);ev['metrics_per_cell']=2;ev['metric_comparisons']=2*len(ev);ev.to_csv(tb/'funding_and_tree_deltas.csv',index=False)
 ev[(ev.model=='OLS')&(ev.h==5)].to_csv(tb/'funding_ols_h5.csv',index=False);ev[ev.model=='TREE'].to_csv(tb/'tree_group_retrain.csv',index=False)
 dr=pd.concat([pd.read_csv(OUT/'tasks'/f'direction_{p}.csv') for p in ['ALL']+list(PERIODS)+MONTHS]);dr['family_comparisons']=len(dr);dr.to_csv(tb/'funding_tertiles.csv',index=False)
 ds=pd.concat([pd.read_csv(OUT/'tasks'/f'direction_spread_{p}.csv') for p in ['ALL']+list(PERIODS)+MONTHS]);ds['family_comparisons']=len(ds);ds.to_csv(tb/'funding_direction_spread.csv',index=False)
 co=pd.concat([pd.read_csv(OUT/'tasks'/f'fundcoef_{p}.csv') for p in ['ALL']+list(PERIODS)]);co['family_comparisons']=len(co);co.to_csv(tb/'funding_conditional_coefficients.csv',index=False)
 fits=pd.concat([pd.read_csv(OUT/'tasks'/f'{predtag(m)}_tree_fits.csv') for m in MONTHS]);fits.to_csv(tb/'tree_hyperparameters.csv',index=False)
 from repair_ale import repair
 shapes=pd.concat([pd.read_csv(OUT/'tasks'/f'{predtag(m)}_shapes.csv') for m in MONTHS],ignore_index=True);shapes,ale_audit=repair(shapes);shapes.to_csv(tb/'pdp_ale_all.csv',index=False);ale_audit.to_csv(tb/'ale_discrete_repair.csv',index=False)
 interactions=pd.concat([pd.read_csv(OUT/'tasks'/f'interactions_{t}.csv') for t in TARGETS]);interactions.to_csv(tb/'interactions_monthly.csv',index=False);interactions.groupby(['target','feature1','feature2']).interaction_share.agg(['mean','median','min','max']).reset_index().to_csv(tb/'interactions_summary.csv',index=False)
 w=pd.read_csv(tb/'rolling_attribution.csv');ranks=[];cors=[]
 for target in TARGETS:
  a=w[(w.h==5)&(w.target==target)].groupby('feature').phi.mean();b=imp[(imp.target==target)&(imp.kind=='feature')].set_index('unit').delta_r2;r=pd.DataFrame({'ols_phi':a,'tree_delta_r2':b});r['ols_rank']=r.ols_phi.rank(ascending=False,method='min');r['tree_rank']=r.tree_delta_r2.rank(ascending=False,method='min');r['rank_gap']=r.tree_rank-r.ols_rank;r['target']=target;r.index.name='feature';ranks.append(r.reset_index());cors.append(dict(target=target,spearman=spearmanr(r.ols_phi,r.tree_delta_r2).statistic))
 ranks=pd.concat(ranks);ranks.to_csv(tb/'ols_tree_ranks.csv',index=False);ranks[ranks.rank_gap.abs()>=8].to_csv(tb/'ols_tree_disagreements.csv',index=False);pd.DataFrame(cors).to_csv(tb/'ols_tree_spearman.csv',index=False)
 top=ranks.assign(joint=lambda x:x.ols_rank+x.tree_rank).groupby('feature').joint.mean().sort_values().head(8).index.to_list();pd.DataFrame({'feature':top,'selection_rank':range(1,len(top)+1)}).to_csv(tb/'shape_features.csv',index=False)
 lengths=pd.concat([pd.read_csv(OUT/'tasks'/f'formation_{y}_length.csv') for y in range(2020,2026)]);lengths.to_csv(tb/'formation_lengths.csv',index=False)
 form=pd.concat([pd.read_csv(OUT/'tasks'/f'formation_{y}_overlap.csv') for y in range(2020,2026)]);additional=[]
 for subset in ['le5','gt5']:
  for feature in ['spot_push','perp_push']:
   chunks=[np.load(OUT/'tasks'/f'formation_{y}_{subset}_{feature}.npz') for y in range(2020,2026)];G=sum(z['G'] for z in chunks);B=sum(z['B'] for z in chunks);C=sum(z['C'] for z in chunks);sy=sum(z['sy'] for z in chunks);n=sum(z['n'] for z in chunks);sse=C-B@np.linalg.pinv(G,rcond=1e-12)@B;sst=C-sy*sy/n;additional.append(dict(year='ALL',subset=subset,feature=feature,n=n,r2=1-sse/sst,sst=sst,sse=sse))
 pd.concat([form,pd.DataFrame(additional)]).to_csv(tb/'formation_linear_overlap.csv',index=False)
 roles=pd.read_csv(tb/'feature_roles.csv');old=pd.read_csv(HOME/'results/2026-12-04_feature_attribution/feature_roles.csv');old.rename(columns={'role':'old_role'},inplace=True);compare=old[['feature','old_role']].merge(roles[['feature','role']],on='feature',how='outer');compare['role']=compare.role.fillna('removed by the user');compare['changed']=compare.old_role!=compare.role;compare.to_csv(tb/'old34_comparison.csv',index=False)
 oldtb=HOME/'results/2026-12-04_feature_attribution/tables';keys=['h','target','scale','feature'];cols=['phi','u','redundancy','sign_stability'];neww=pd.read_csv(tb/'w2020_summary.csv');oldw=pd.read_csv(oldtb/'w2020_summary.csv');changes=oldw[keys+cols].merge(neww[keys+cols],on=keys,suffixes=('_old34','_final23'))
 for col in cols:changes[col+'_change']=changes[col+'_final23']-changes[col+'_old34']
 changes.to_csv(tb/'old34_attribution_change.csv',index=False)
 oldo=pd.read_csv(oldtb/'pooled_oos_attribution.csv');newo=pd.read_csv(tb/'pooled_oos_attribution.csv');modelkeys=['h','target','scale'];modelcomp=oldo[modelkeys+['r2_oos']].drop_duplicates().merge(newo[modelkeys+['r2_oos']].drop_duplicates(),on=modelkeys,suffixes=('_old34','_final23'));modelcomp['delta_r2']=modelcomp.r2_oos_final23-modelcomp.r2_oos_old34;modelcomp.to_csv(tb/'old34_oos_model_comparison.csv',index=False)
 times=[dict(json.loads((OUT/'timing'/f'{m}.json').read_text()),kind='OLS',month=m) for m in MONTHS]+[dict(json.loads((OUT/'timing'/f'{predtag(m)}_predict.json').read_text()),kind='TREE_FUND',month=m) for m in MONTHS];pd.DataFrame(times).to_csv(tb/'timing.csv',index=False)
 checks=[]
 for m in MONTHS:
  for r in json.loads((OUT/'checks'/f'{predtag(m)}_predict.json').read_text()):checks.append(dict(month=m,**r))
 pd.DataFrame(checks).to_csv(tb/'tree_funding_acceptance.csv',index=False)
 stability=[]
 for key,g in ev[(ev.model=='TREE')&ev.period.isin(MONTHS)&(ev['drop']=='DRV')].groupby(['target']):
  target=key[0] if isinstance(key,tuple) else key
  for period in PERIODS:
   v=g[g.period.map(period_for)==period].sort_values('period');vals=v.delta_ic.to_numpy();months=v.period.to_list();sd=np.std(vals,ddof=1) if len(vals)>1 else np.nan;mean=vals.mean();inside=np.mean(abs(vals-mean)<=.05);changes=[abs(vals[j]-vals[j-1]) for j in range(1,len(vals)) if pd.Period(months[j],'M').ordinal-pd.Period(months[j-1],'M').ordinal==1];jump=max(changes,default=0);grade='P1 reported separately' if period=='P1' else ('volatile' if sd>.08 or jump>.15 else ('steady' if sd<=.04 and inside>=.8 and jump<=.1 else 'moderate'));stability.append(dict(target=target,period=period,sd=sd,inside_share=inside,max_adjacent_jump=jump,grade=grade))
 pd.DataFrame(stability).to_csv(tb/'drv_delta_stability.csv',index=False)
 print('EXTRA_MERGE_DONE',len(ev),'comparisons',flush=True)
if __name__=='__main__':main()
