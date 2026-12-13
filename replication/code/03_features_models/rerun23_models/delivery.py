# Resolve all research inputs and outputs through the public configuration.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
"""Assemble final tables, differences, provenance and ledger specification."""
from common import *
import pickle
from final import MODELS
import csv,re,io
T=RESULT/'tables'
MODELKEY={**{f'M{i}':i for i in range(6)},**{s[0]:i for i,s in enumerate(MODELS)}}
def save(df,name):
 assert 'feature_set' in df;write_csv(df,T/name,index=False)
def assemble():
 A=pd.concat([pd.read_csv(OUT/'eval'/f'A_{k}.csv') for k in range(48)]+[pd.read_csv(T/'legacy_period_metrics.csv')],ignore_index=True);A['model_key']=A.model.map(MODELKEY);keys=['feature_set','horizon','period','month','driver','role','scale','scheme','model_key'];assert not A.duplicated(keys).any();save(A,'period_metrics.csv')
 save(pd.concat([pd.read_csv(OUT/'eval'/f'A_feature_delta_{k}.csv') for k in range(48)],ignore_index=True),'A_23_minus_legacy.csv')
 for name in ['path_coefficients_2020','cv_curves_2020','entry_order_2020','rolling_kept_lists','rolling_retention_frequency','core_criteria','rolling_window_evidence','rolling_alpha_selected','group_path_2020']:
  save(pd.concat([pd.read_csv(T/('legacy_B_'+name+'.csv')),pd.read_csv(T/('B_'+name+'.csv'))],ignore_index=True),'comparison_B_'+name+'.csv')
 selected=[]
 for fs,prefix in [('legacy','legacy_B_'),('final23','B_')]:
  cv=pd.read_csv(T/(prefix+'cv_curves_2020.csv'));en=pd.read_csv(T/(prefix+'entry_order_2020.csv'));cv=cv[cv.version=='main'];en=en[en.version=='main']
  for (h,target),part in cv.groupby(['h','target']):
   mn=part[part.is_alpha_min].iloc[0];se=part[part.is_alpha_1se].iloc[0];q=en[(en.h==h)&(en.target==target)];selected.append(dict(feature_set=fs,h=h,target=target,scale=target.split('_')[-1],alpha_min=mn.alpha,alpha_1se=se.alpha,cv_mse_min=mn.cv_mse,cv_se_at_min=mn.cv_se,nonzero_alpha_1se=int(q.nonzero_alpha_1se.sum()),nonzero_alpha_min=int(q.nonzero_alpha_min.sum())))
 selected=pd.DataFrame(selected);save(selected,'B_selected_2020.csv')
 counts=[];terms=[]
 for fs,folder in [('legacy','legacy/B/sel'),('final23','final23/B/sel')]:
  path=pickle.load(open(OUT/folder/'sel2020.pkl','rb'))
  for (version,scale),results in path.items():
   if version=='V2clusters':continue
   for (h,target),r in results.items():
    for i,alpha in enumerate(r['alphas']):counts.append(dict(feature_set=fs,version=version,scale=scale,h=h,target=target,alpha=alpha,n_nonzero=sum(int(v[i]) for v in r['nz'].values())))
    for j,term in enumerate(r['names']):terms.append(pd.DataFrame(dict(feature_set=fs,version=version,scale=scale,h=h,target=target,term=term,owner=r['owners'][j],alpha=r['alphas'],coef=r['coefs'][j])))
 save(pd.DataFrame(counts),'B_path_nonzero_counts.csv');save(pd.concat(terms,ignore_index=True),'B_path_terms_2020.csv')
 z=selected[selected.feature_set=='final23'].merge(selected[selected.feature_set=='legacy'],on=['h','target','scale'],suffixes=('_final23','_legacy'));z['feature_set']='final23'
 for col in ['alpha_min','alpha_1se','nonzero_alpha_1se','nonzero_alpha_min']:z['delta_'+col]=z[col+'_final23']-z[col+'_legacy']
 save(z,'B_selected_23_minus_legacy.csv')
 groups=[]
 for fs,path in [('legacy',HOME/'results/2026-12-03_models_pruning/tables/frozen_group_decisions.csv'),('final23',T/'frozen_group_decisions.csv')]:
  df=pd.read_csv(path);df=df[df.horizon==5].copy();df['target_pass']=(df.ci_lo>0)&(df.delta_r2>=.0005)
  for group,part in df.groupby('group'):groups.append(dict(feature_set=fs,group=group,targets_passing=int(part.target_pass.sum()),group_pass=part.target_pass.sum()>=3))
 gdf=pd.DataFrame(groups);save(gdf,'B_group_tests.csv');save(gdf.groupby('feature_set').agg(groups_passing=('group_pass','sum'),n_groups=('group','size')).reset_index(),'B_group_summary.csv')
 cg=[];summ=[]
 for protocol,hs in [('K5S',[1,5]),('K5_legacy_protocol',[5,60])]:
  for h in hs:
   cg.append(pd.read_csv(T/f'C_{protocol}_group_h{h}.csv'))
   for scale in ['norm','bps']:
    vv=pd.read_csv(T/f'C_{protocol}_vif_windows_h{h}.csv');vv=vv[vv.scale==scale];cc=pd.read_csv(T/f'C_{protocol}_condition_numbers_h{h}.csv');cc=cc[cc.scale==scale]
    summ.append(dict(feature_set='final23',protocol=protocol,h=h,scale=scale,vif_median=float(np.nanmedian(vv.vif)),condition_before_median=float(np.median(cc.condition_before)),condition_after_median=float(np.median(cc.condition_after)),n_columns_median=float(np.median(cc.n_columns)),n_retained_median=float(np.median(cc.n_retained))))
 old=pd.read_csv(T/'legacy_C_group_importance.csv');old['protocol']='K5_legacy_protocol';cg.append(old);save(pd.concat(cg,ignore_index=True),'comparison_C_group_importance.csv')
 for h in [5,60]:
  for scale in ['norm','bps']:
   v=[];cc=[]
   for m in MONTHS:
    p=OUT/'legacy/C/diagnostics'/f'{m}_h{h}_{scale}';v.extend(np.load(str(p)+'.npz')['vif']);cc.append(json.loads(p.with_suffix('.json').read_text()))
   summ.append(dict(feature_set='legacy',protocol='K5_legacy_protocol',h=h,scale=scale,vif_median=float(np.nanmedian(v)),condition_before_median=float(np.median([q['condition_before'] for q in cc])),condition_after_median=float(np.median([q['condition_after'] for q in cc])),n_columns_median=float(np.median([q['n_columns'] for q in cc])),n_retained_median=float(np.median([q['n_retained'] for q in cc]))))
 save(pd.DataFrame(summ),'C_diagnostics_summary.csv')
 new=pd.concat(cg[:-1]);new=new[new.protocol=='K5_legacy_protocol'];z=new.merge(old,on=['protocol','h','target','scale','group'],suffixes=('_final23','_legacy'),how='outer');z['feature_set']='final23'
 for col in ['drop_dR2_pp','add_to_B1s_dR2_pp']:z['delta_'+col]=z[col+'_final23']-z[col+'_legacy']
 z['applicability']=np.where(z.drop_dR2_pp_final23.isna(),'not applicable to 23 features','direct comparison under original protocol');save(z,'C_23_minus_legacy.csv')
 dnew=pd.concat([pd.read_csv(T/f'D_pooled_h{h}.csv') for h in [1,5]],ignore_index=True);save(dnew,'D_pooled.csv');save(pd.concat([pd.read_csv(T/f'D_age_h{h}.csv') for h in [1,5]],ignore_index=True),'D_age.csv');save(pd.concat([pd.read_csv(T/f'D_composition_h{h}.csv') for h in [1,5]],ignore_index=True),'D_composition.csv')
 oldrows=[]
 for K in [5,1]:
  for h in [1,5]:
   cols=['event_id']+[f'{target}_{s}' for target in ['Y_cs_norm','Y_cp_norm','Y_cs_bps','Y_cp_bps'] for s in ['actual','L0','FULL1s']]
   P=pd.concat([pd.read_parquet(ROOT/f'wf_v4_K{K}/tasks'/f'{m}_h{h}_main_preds.parquet',columns=cols) for m in MONTHS],ignore_index=True)
   for target in ['Y_cs_norm','Y_cp_norm','Y_cs_bps','Y_cp_bps']:
    y=P[target+'_actual'].to_numpy(float);x=P[target+'_FULL1s'].to_numpy(float);l0=P[target+'_L0'].to_numpy(float);se=np.sum((y-x)**2);oldrows.append(dict(feature_set='legacy',rule='K5S' if K==5 else 'K1',horizon=h,target=target,scale=target.split('_')[-1],n=len(P),protocol='original protocol reconciliation row',model='FULL1s',ic=np.corrcoef(x,y)[0,1],r2_centered=1-se/np.sum((y-y.mean())**2),r2_train=1-se/np.sum((y-l0)**2)))
 dold=pd.DataFrame(oldrows);save(dold,'legacy_D_ownmean.csv');save(pd.concat([dold,dnew],ignore_index=True),'comparison_D_pooled.csv');z=dnew.merge(dold,on=['rule','horizon','target','scale'],suffixes=('_final23','_legacy'));z['feature_set']='final23'
 for col in ['ic','r2_centered','r2_train','n']:z['delta_'+col]=z[col+'_final23']-z[col+'_legacy']
 z['caveat']='h5 changes features and past endpoint eligibility; legacy predictions float32; descriptive differences';save(z,'D_23_minus_legacy.csv')
 # Feature scale is a training-window quantity, separate from refitted group gain.
 e=load(DEV_MONTHS[:12],'feature_scale_2020');sc=[]
 for fs in ['legacy','final23']:
  base=reuse(fs=='final23','feature_scale_summary');tr=base.trainmask(e,DEV_MONTHS[:12])
  for scale in ['norm','bps']:
   X=base.build(e,scale=='norm',1);p=base.Prep().fit(X,tr)
   for f,(med,lo,hi,mu,sd,flag) in p.par.items():sc.append(dict(feature_set=fs,scale=scale,feature=f,training_median=med,winsor_lo=lo,winsor_hi=hi,winsor_mean=mu,winsor_sd=sd,has_missing_indicator=flag,training_months='2020-01..12 with purge',protocol='K5S common training window',estimator='feature scale; distinct from independent prediction gain'))
 save(pd.DataFrame(sc),'C_feature_scale.csv')
 statuses=[('A','legacy rule B and per-window reselection','not repeated (post hoc or exploratory)'),('B','post hoc five feature list','not repeated'),('C','STATE and columns unique to the legacy 34 feature specification','not applicable to 23 features')];save(pd.DataFrame([dict(feature_set='final23',task=a,item=b,status=c) for a,b,c in statuses]),'scope_status.csv')
 summary=[]
 def add(key,value,file,row,col):summary.append(dict(feature_set='final23',key=key,value=value,source_file=file,source_row=row,source_column=col))
 q=A[(A.feature_set=='final23')&(A.horizon==5)&(A.period=='ALL')&(A.driver=='combined')&(A.role=='following')&(A.scale=='bps')]
 for model,key,col in [('O23','o23_follow_bp_ic','ic'),('L23','lasso_follow_bp_delta_ic','delta_ic'),('L23','lasso_follow_bp_delta_ic_lo','delta_ic_lo'),('L23','lasso_follow_bp_delta_ic_hi','delta_ic_hi')]:
  idx=q[q.model==model].index[0];add(key,A.loc[idx,col],'period_metrics.csv',int(idx),col)
 criteria=pd.read_csv(T/'B_core_criteria.csv');add('registered_core_n',int(criteria.core.sum()),'B_core_criteria.csv','sum','core');obj=json.loads((RESULT/'features_pruned.json').read_text());add('pruned_features_n',len(obj['features']),'../features_pruned.json',0,'features.length')
 p=dnew[(dnew.horizon==5)&(dnew.target=='Y_cs_bps')].set_index('rule');add('K1_retained_share_h5',float(p.loc['K1','n']/p.loc['K5S','n']),'D_pooled.csv','ratio','n');save(pd.DataFrame(summary),'report_summary.csv')
 print('ASSEMBLED',len(A),'A rows',len(dnew),'D rows',flush=True)

if __name__=='__main__':assemble()
