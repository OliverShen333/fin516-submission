# Resolve all research inputs and outputs through the public configuration.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
"""Finish requested comparisons and collect evidence from completed RR1 outputs."""
from common import *
import csv,subprocess,collections,datetime
T=RESULT/'tables'

def supplements():
    # These are descriptions of the registered correlation matrices, not a new fit.
    clusters=[];details=[]
    for fs,proto,hs,root in [('legacy','K5_legacy_protocol',[5,60],OUT/'legacy/C'),
                            ('final23','K5S',[1,5],OUT/'final23/C/K5S'),
                            ('final23','K5_legacy_protocol',[5,60],OUT/'final23/C/K5_legacy_protocol')]:
        for h in hs:
            for scale in ['norm','bps']:
                if fs=='legacy':
                    name=f'legacy_C_corr_matrix_median_h{h}'+('_bps' if scale=='bps' else '')+'.csv'
                else:name=f'C_{proto}_corr_h{h}_{scale}.csv'
                df=pd.read_csv(T/name);names=df.feature.tolist();mat=df[names].to_numpy(float)
                left=set(range(len(names)));group=0
                while left:
                    group+=1;start=min(left);left.remove(start);members={start};front=[start]
                    while front:
                        i=front.pop();adj={j for j in left if abs(mat[i,j])>=.7}
                        left-=adj;members|=adj;front.extend(adj)
                    for i in sorted(members):
                        clusters.append(dict(feature_set=fs,protocol=proto,h=h,scale=scale,cluster=group,feature=names[i],cluster_size=len(members),criterion='abs(median training correlation) >= 0.7; descriptive'))
                for month in MONTHS:
                    meta=json.loads((root/'diagnostics'/f'{month}_h{h}_{scale}.json').read_text())
                    for key in ['constants','duplicates','dependencies']:
                        for entry in meta[key]:
                            details.append(dict(feature_set=fs,protocol=proto,h=h,scale=scale,month=month,kind=key,detail=json.dumps(entry,ensure_ascii=False)))
    write_csv(pd.DataFrame(clusters),T/'C_correlation_clusters.csv',index=False)
    write_csv(pd.DataFrame(details,columns=['feature_set','protocol','h','scale','month','kind','detail']),T/'C_constant_duplicate_dependency.csv',index=False)
    stats=[]
    for proto,hs in [('K5S',[1,5]),('K5_legacy_protocol',[5,60])]:
        for h in hs:
            cc=pd.read_csv(T/f'C_{proto}_condition_numbers_h{h}.csv')
            vv=pd.read_csv(T/f'C_{proto}_vif_by_feature_h{h}.csv')
            for scale in ['norm','bps']:
                c=cc[cc.scale==scale];v=vv[vv.scale==scale]
                stats.append(dict(feature_set='final23',protocol=proto,h=h,scale=scale,
                                  n_columns_first=c.iloc[0].n_columns,n_retained_first=c.iloc[0].n_retained,
                                  vif_ge10_features=int((v.vif_median>=10).sum()),
                                  condition_after_min=c.condition_after.min(),condition_after_max=c.condition_after.max()))
    write_csv(pd.DataFrame(stats),T/'C_replacement_stats.csv',index=False)
    old=pd.concat([pd.read_csv(T/f'legacy_D_age_h{h}.csv') for h in [1,5]],ignore_index=True)
    old=old[old.layer=='FULL1s'].copy();old['rule']=old.variant.map({'K5':'K5S','K1':'K1'});old['protocol']='original protocol reconciliation row'
    new=pd.read_csv(T/'D_age.csv');write_csv(pd.concat([old,new],ignore_index=True),T/'comparison_D_age.csv',index=False)
    keys=['rule','horizon','target','leg','target_age_group'];z=new.merge(old,on=keys,suffixes=('_final23','_legacy'),validate='one_to_one');z['feature_set']='final23'
    for c in ['n','sse','sst','pooled_oos_r2']:z['delta_'+c]=z[c+'_final23']-z[c+'_legacy']
    z['caveat']='h5 includes changed history eligibility; float32 legacy; descriptive difference'
    write_csv(z,T/'D_age_23_minus_legacy.csv',index=False)
    # Put every field of the registered core criteria side by side by feature.
    old=pd.read_csv(T/'legacy_B_core_criteria.csv');new=pd.read_csv(T/'B_core_criteria.csv')
    z=new.merge(old,on='feature',suffixes=('_final23','_legacy'),how='outer');z['feature_set']='final23'
    for c in ['n_targets_nonzero','min_freq']:z['delta_'+c]=z[c+'_final23']-z[c+'_legacy']
    z['applicability']=np.where(z.feature_set_final23.isna(),'not applicable to 23 features','shared feature')
    write_csv(z,T/'B_core_23_minus_legacy.csv',index=False)
    print('SUPPLEMENT_TABLES_READY',flush=True)

def summary():
    a=pd.read_csv(T/'period_metrics.csv');rows=[]
    for fs,model in [('legacy','M4'),('final23','L23')]:
        r=a[(a.feature_set==fs)&(a.horizon==5)&(a.period=='ALL')&(a.driver=='combined')&(a.role=='following')&(a.scale=='bps')&(a.model==model)].iloc[0]
        rows.append(dict(feature_set=fs,task='A',metric='h5 following bp lasso minus full OLS IC',value=r.delta_ic,ci_lo=r.delta_ic_lo,ci_hi=r.delta_ic_hi))
    for fs,prefix in [('legacy','legacy_'),('final23','')]:
        core=json.loads((RESULT/(prefix+'core_features.json')).read_text())
        rows.append(dict(feature_set=fs,task='B',metric='registered core feature count',value=len(core['registered_core']),ci_lo=np.nan,ci_hi=np.nan))
    c=pd.read_csv(T/'comparison_C_group_importance.csv')
    for fs,proto in [('legacy','K5_legacy_protocol'),('final23','K5S')]:
        r=c[(c.feature_set==fs)&(c.protocol==proto)&(c.h==5)&(c.target=='Y_cs_norm')&(c.group=='DEV')].iloc[0]
        rows.append(dict(feature_set=fs,task='C',metric='h5 spot norm DEV refit loss pp; protocols explicit',value=r.drop_dR2_pp,ci_lo=r.drop_ci_lo_pp,ci_hi=r.drop_ci_hi_pp))
    d=pd.read_csv(T/'D_pooled.csv')
    for rule in ['K5S','K1']:
        r=d[(d.rule==rule)&(d.horizon==5)&(d.target=='Y_cs_norm')].iloc[0]
        rows.append(dict(feature_set='final23',task='D',metric='h5 spot norm '+rule+' pooled IC',value=r.ic,ci_lo=r.ic_lo,ci_hi=r.ic_hi))
    frame=pd.DataFrame(rows);write_csv(frame,T/'conclusion_comparison.csv',index=False)
    lines=['','## Numerical comparisons (95% intervals)','', '|Task|Feature set / metric|Value|Interval|','|---|---|---:|---|']
    for r in frame.itertuples():
        ci='' if pd.isna(r.ci_lo) else f'[{r.ci_lo:.9g}, {r.ci_hi:.9g}]'
        lines.append(f'|{r.task}|{r.feature_set}: {r.metric}|{r.value:.9g}|{ci}|')
    with (RESULT/'README.md').open('a') as f:f.write('\n'.join(lines)+'\n')
    print(frame.to_string(index=False),flush=True)

if __name__=='__main__':
    {'supplements':supplements,'summary':summary}[sys.argv[1]]()
