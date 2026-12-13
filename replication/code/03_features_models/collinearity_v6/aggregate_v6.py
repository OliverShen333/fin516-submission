"""Parallel part(h) then merge; preserves v4 float32 prediction aggregation."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import analytic as _parity
_fin_sys.path.insert(0, str(_fin_package.parent))
from replication.code.driver_v8.atomic import atomic_csv, atomic_parquet
import os,sys,json,time
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0,_fin_config.resolve('legacy', 'scripts'))
from signal_io import ROOT,DEV_MONTHS
OUT=ROOT/os.environ.get('WF_OUT','wf_v6_collin_K5')
RESULT=Path(os.environ.get('COLLIN_RESULT',_fin_config.resolve('repo', 'results/2026-12-02_collinearity')))
TABLE=RESULT/'tables';TABLE.mkdir(parents=True,exist_ok=True)
MONTHS=os.environ.get('WF_MONTHS',','.join(DEV_MONTHS[12:])).split(',')
assert all(m in DEV_MONTHS[12:] for m in MONTHS)
GROUPS=['DEV','SPOT_LAGS','PERP_LAGS','DRV','FORM_REST','STATE','FUND','RECENT1S']
TARGETS=['Y_cs_norm','Y_cp_norm','Y_cs_bps','Y_cp_bps']

def part(h):
    t0=time.perf_counter();P=pd.concat([pd.read_parquet(OUT/'tasks'/f'{m}_h{h}_main_preds.parquet') for m in MONTHS],ignore_index=True)
    days=sorted(P.day.unique());di=P.day.map({x:i for i,x in enumerate(days)}).to_numpy();nd=len(days)
    rng=np.random.default_rng(20261201+h*10);B=9999;L=7;nb=int(np.ceil(nd/L))
    st=rng.integers(0,nd-L+1,(B,nb));idx=(st[:,:,None]+np.arange(L)).reshape(B,-1)[:,:nd]
    rows=[];pooled=[]
    for target in TARGETS:
        scale='norm' if target.endswith('norm') else 'bps'
        ok=P[f'{target}_actual'].notna().to_numpy();y=P.loc[ok,f'{target}_actual'].to_numpy();dd=di[ok]
        layers=['L0','B1s','FULL1s']+['DROP_'+g for g in GROUPS]+['ADD_'+g for g in GROUPS[:-1]]
        sse={l:np.bincount(dd,(y-P.loc[ok,f'{target}_{l}'].to_numpy())**2,nd) for l in layers}
        sst=sse['L0'];tot=sst.sum()
        for l in layers:pooled.append(dict(h=h,target=target,scale=scale,layer=l,pooled_oos_r2=1-sse[l].sum()/tot,n_test=int(ok.sum())))
        boot_den=sst[idx].sum(1)
        def gain(a,b):
            diff=sse[a]-sse[b];bs=diff[idx].sum(1)/boot_den
            lo,hi=np.quantile(bs,[.025,.975]);return [float(100*diff.sum()/tot),float(100*lo),float(100*hi)]
        for g in GROUPS:
            dr,dl,du=gain('DROP_'+g,'FULL1s')
            ar,al,au=gain('B1s','ADD_'+g) if g!='RECENT1S' else [np.nan]*3
            verdict='This group contributes independently' if dr>=.10 and dl>0 else 'Other features cover the information in this group'
            rows.append(dict(h=h,target=target,scale=scale,group=g,drop_dR2_pp=dr,drop_ci_lo_pp=dl,drop_ci_hi_pp=du,add_to_B1s_dR2_pp=ar,add_ci_lo_pp=al,add_ci_hi_pp=au,judgement=verdict))
    atomic_csv(pd.DataFrame(rows), TABLE/f'group_importance_h{h}.csv',index=False)
    atomic_csv(pd.DataFrame(pooled), TABLE/f'pooled_r2_h{h}.csv',index=False)
    (TABLE/f'aggregate_timing_h{h}.json').write_text(json.dumps({'wall_s':time.perf_counter()-t0,'months':MONTHS}))

def merge():
    pairs=[];vifs=[];constants=[];dups=[];deps=[];conds=[];checks=[];groupcounts=[];countchecks=[]
    for h in [5,60]:
        for scale in ['norm','bps']:
            records=[];allnames=set()
            for m in MONTHS:
                base=OUT/'diagnostics'/f'{m}_h{h}_{scale}'
                a=np.load(str(base)+'.npz');meta=json.loads(base.with_suffix('.json').read_text());names=list(a['names']);allnames.update(names);records.append((names,a['corr'],a['vif'],meta))
            ns=sorted(allnames);ix={n:i for i,n in enumerate(ns)};cs=np.full((len(records),len(ns),len(ns)),np.nan);vs=np.full((len(records),len(ns)),np.nan)
            for k,(names,c,v,meta) in enumerate(records):
                ids=[ix[n] for n in names];cs[k][np.ix_(ids,ids)]=c;vs[k,ids]=v
                tags={'h':h,'scale':scale,'month':meta['month']}
                constants.extend([{**tags,'feature':n} for n in meta['constants']])
                dups.extend([{**tags,**r} for r in meta['duplicates']]);deps.extend([{**tags,**r} for r in meta['dependencies']]);checks.extend([{**tags,**r} for r in meta['checks']])
                conds.append({**tags,**{c:meta[c] for c in ['condition_before','condition_without_constants','condition_after','n_columns','n_retained','n_train']}})
                groupcounts.extend([{**tags,'group':g,'count':len(cols),'columns':'|'.join(cols),'drop_columns':'|'.join(meta['drop_assertions'][g]),'pass':not bool(set(cols)&set(meta['drop_assertions'][g]))} for g,cols in meta['groups'].items()])
                nsum=sum(len(cols) for cols in meta['groups'].values())
                countchecks.append({**tags,'full_feature_count':meta['n_columns'],'sum_group_feature_counts':nsum,'full_count_with_intercept':meta['n_columns']+1,'passed':nsum==meta['n_columns']})
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter('ignore',RuntimeWarning)
                med=np.nanmedian(cs,0);mn=np.nanmin(cs,0);mx=np.nanmax(cs,0)
                vm=np.nanmedian(vs,0);vmax=np.nanmax(vs,0)
            suffix='' if scale=='norm' else '_bps'
            matrix=pd.DataFrame(med,index=pd.MultiIndex.from_arrays([[scale]*len(ns),ns],names=['scale','feature']),columns=ns)
            atomic_csv(matrix, TABLE/f'corr_matrix_median_h{h}{suffix}.csv')
            for i,n in enumerate(ns):
                valid=np.isfinite(cs[:,i,i]);vvalid=~np.isnan(vs[:,i]);vn=int(vvalid.sum())
                vifs.append(dict(h=h,scale=scale,feature=n,vif_median=vm[i],vif_max=vmax[i],share_ge5=float((vs[vvalid,i]>=5).mean()) if vn else np.nan,share_ge10=float((vs[vvalid,i]>=10).mean()) if vn else np.nan,n_windows=vn,n_windows_nonconstant=int(valid.sum())))
                for j in range(i+1,len(ns)):
                    ok=np.isfinite(cs[:,i,j]);pairs.append(dict(h=h,scale=scale,feature1=n,feature2=ns[j],corr_median=med[i,j],corr_min=mn[i,j],corr_max=mx[i,j],share_abs_ge07=float((np.abs(cs[ok,i,j])>=.7).mean()) if ok.any() else np.nan,n_windows=int(ok.sum())))
    for name,rows in [('corr_pairs',pairs),('vif_by_feature',vifs),('constant_columns',constants),('exact_duplicates',dups),('dependent_columns',deps),('condition_numbers',conds),('vif_lstsq_checks',checks),('group_column_assertions',groupcounts)]:
        frame=pd.DataFrame(rows)
        if frame.empty:frame=pd.DataFrame(columns=['h','scale','month','columns'])
        atomic_csv(frame, TABLE/f'{name}.csv',index=False)
    p=pd.DataFrame(pairs);p['abs_corr_median']=p.corr_median.abs();atomic_csv(p.sort_values('abs_corr_median',ascending=False).groupby(['h','scale']).head(40), TABLE/'corr_top40.csv',index=False)
    atomic_csv(p[p.share_abs_ge07>0].sort_values(['h','scale','abs_corr_median'],ascending=[True,True,False]), TABLE/'corr_pairs_high_any.csv',index=False)
    atomic_csv(pd.DataFrame(countchecks), TABLE/'group_count_checks.csv',index=False)
    for name in ['group_importance','pooled_r2']:
        atomic_csv(pd.concat([pd.read_csv(TABLE/f'{name}_h{h}.csv') for h in [5,60]],ignore_index=True), TABLE/f'{name}.csv',index=False)
    acceptance()

def acceptance():
    rows=[]
    for h in [5,60]:
        for m in MONTHS:
            new=pd.read_csv(OUT/'tasks'/f'{m}_h{h}_metrics.csv');old=pd.read_csv(ROOT/'wf_v4_K5'/'tasks'/f'{m}_h{h}_metrics.csv')
            a=new[(new.layer=='FULL1s')&new.target.isin(TARGETS)];b=old[(old.layer=='FULL1s')&old.target.isin(TARGETS)]
            z=a.merge(b,on=['rule','horizon','target','layer'],suffixes=('_new','_old'));assert len(z)==4
            for _,r in z.iterrows():
                for metric in ['n_train','n_test']+(['sse','sst','oos_r2'] if m=='2021-01' else []):
                    err=abs(r[metric+'_new']-r[metric+'_old']);tol=1e-9 if metric in ['sse','sst','oos_r2'] else 1
                    rows.append(dict(check='monthly_'+metric,h=h,month=m,target=r.target,abs_error=err,tolerance=tol,passed=bool(_parity.matches(r[metric+'_new'],r[metric+'_old'],column=metric))))
    if len(MONTHS)==60:
        old=pd.read_csv(ROOT/'wf_v4_K5'/'summary'/'pooled_r2.csv');new=pd.read_csv(TABLE/'pooled_r2.csv')
        z=new[new.layer=='FULL1s'].merge(old[(old.layer=='FULL1s')&(old.rule=='main')],left_on=['h','target','layer'],right_on=['horizon','target','layer'],suffixes=('_new','_old'))
        assert len(z)==8
        for _,r in z.iterrows():
            err=abs(r.pooled_oos_r2_new-r.pooled_oos_r2_old);rows.append(dict(check='pooled_full',h=r.h,target=r.target,abs_error=err,tolerance=1e-6,passed=bool(err<1e-6)))
    atomic_csv(pd.DataFrame(rows), TABLE/'acceptance_numeric.csv',index=False)
    checks=pd.read_csv(TABLE/'vif_lstsq_checks.csv');groups=pd.read_csv(TABLE/'group_column_assertions.csv');counts=pd.read_csv(TABLE/'group_count_checks.csv')
    report=['# ACCEPTANCE',f'Numerical checks: {len(rows)}, passed {sum(r["passed"] for r in rows)}.',f'Independent VIF checks: {len(checks)}, passed {int(checks["pass"].sum())}, max absolute error {checks.abs_error.max():.12g}.',f'Group drop assertions: {len(groups)}, passed {int(groups["pass"].sum())}.',f'Group feature count checks: {len(counts)}, passed {int(counts.passed.sum())}; full feature counts {sorted(counts.full_feature_count.unique().tolist())}, plus one global intercept.','See tables/acceptance_numeric.csv, vif_lstsq_checks.csv, group_column_assertions.csv, group_count_checks.csv.']
    (RESULT/'ACCEPTANCE.md').write_text('\n\n'.join(report)+'\n')
    print('\n'.join(report),flush=True)

if __name__=='__main__':
    if sys.argv[1]=='part':part(int(sys.argv[2]))
    else:merge()
