"""Assemble tables, independent reconciliations, paired contrasts and report."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
from run import *
from table import MODELS,LABELS
import hashlib,platform
def collect(name,n):
    paths=[OUT/'parts'/f'{name}_{k}.csv' for k in range(n)]
    assert all(p.exists() for p in paths),[str(p) for p in paths if not p.exists()]
    d=pd.concat([pd.read_csv(p,float_precision='round_trip') for p in paths],ignore_index=True)
    if 'sample' in d:d['sample']=d['sample'].astype(str)
    return d
def read(name):return pd.read_csv(OUT/'tables'/name,float_precision='round_trip')
def select(d,**kw):
    q=d
    for k,v in kw.items():q=q[q[k].eq(v)]
    assert len(q)==1,(kw,len(q))
    return q.iloc[0]
def paired():
    draws={}
    for k in range(48):
        with np.load(OUT/'parts'/f'draws_{k}.npz') as z:
            for name in z.files:
                assert name.count('|')==6,name
                draws[tuple(name.split('|'))]=z[name]
    rows=[]
    for key,a in draws.items():
        sample,period,driver,role,scale,model,scheme=key
        if role not in ['leading','CS']:continue
        other='following' if role=='leading' else 'CP'
        b=draws[(sample,period,driver,other,scale,model,scheme)]
        for j,method in enumerate(['pooled','within_month_demeaned','monthly_mean']):
            delta=a[:,j]-b[:,j];lo,hi=np.nanquantile(delta,[.025,.975])
            rows.append(dict(sample=sample,period=period,driver=driver,scale=scale,model=model,bin_scheme=scheme,ic_method=method,comparison='leader_minus_follower' if role=='leading' else 'spot_minus_perp',delta_ic_lo=lo,delta_ic_hi=hi,valid_bootstrap_draws=int(np.isfinite(delta).sum()),seed=SEED,reps=B,block_days=7))
    d=read('overall_IC.csv');res=read('D_residual_IC.csv');points=pd.concat([d,res],ignore_index=True)
    for r in rows:
        role0,role1=('leading','following') if r['comparison']=='leader_minus_follower' else ('CS','CP')
        kw={k:r[k] for k in ['sample','period','driver','scale','model','bin_scheme','ic_method']}
        a=select(points,**kw,role=role0);b=select(points,**kw,role=role1)
        r.update(n=int(a.n),days=int(a.days),delta_ic=a.ic-b.ic,small_sample=a.small_sample)
        if r['driver']!='combined':
            r['event_leader']='spot' if r['driver']=='spot_dominant' else 'perp'
    save(pd.DataFrame(rows),'tables/paired_IC_differences.csv')
    # Direct evidence of how monthly centering changes each paired advantage.
    changes=[]
    for key,a in draws.items():
        sample,period,driver,role,scale,model,scheme=key
        if scheme!='none':continue
        for j,name in [(1,'pooled_minus_within_month'),(2,'pooled_minus_monthly_mean')]:
            delta=a[:,0]-a[:,j];lo,hi=np.nanquantile(delta,[.025,.975])
            changes.append(dict(sample=sample,period=period,driver=driver,role=role,scale=scale,model=model,comparison=name,delta_ic_lo=lo,delta_ic_hi=hi,delta_ic=select(d,sample=sample,period=period,driver=driver,role=role,scale=scale,model=model,ic_method='pooled').ic-select(d,sample=sample,period=period,driver=driver,role=role,scale=scale,model=model,ic_method=['','within_month_demeaned','monthly_mean'][j]).ic))
    save(pd.DataFrame(changes),'tables/IC_aggregation_changes.csv')
def reconcile():
    d=read('overall_IC.csv');d=d[d.ic_method.eq('pooled')];checks=[]
    A=pd.read_csv(BASE/'results/2026-12-06_referee_pkg1/tables/A_baselines.csv',float_precision='round_trip')
    for _,r in d[d['sample'].eq('2021-2025')&d.period.isin(['ALL','P1','P2'])].iterrows():
        kw={k:r[k] for k in ['model','scale','role','period','driver']}
        ref=select(A,**kw)
        for key in ['n','ic','ic_lo','ic_hi']:
            delta=r[key]-ref[key];checks.append(dict(source='A_baselines.csv',**kw,metric=key,diff=delta,passed=abs(delta)<1e-9))
    # OOS source has role metrics; C stores physical-leg O23 with same target stream.
    C=pd.read_csv(BASE/'results/2026-12-07_ols_groups/tables/C_ols_only_models.csv',float_precision='round_trip')
    for _,r in d[d['sample'].eq('2026')&d.model.eq('O23')].iterrows():
        target={'CS':'cs','CP':'cp'}.get(r.role,r.role)
        q=select(C,sample='2026',model='O23',target=target,scale=r.scale,subset=r.driver)
        for key in ['n','ic','ic_lo','ic_hi']:
            delta=r[key]-q[key];checks.append(dict(source='C_ols_only_models.csv OOS',model=r.model,scale=r.scale,role=r.role,period=r.period,driver=r.driver,metric=key,diff=delta,passed=abs(delta)<1e-9))
    # Every role/physical alias in the 2x2 is numerically identical on the same events.
    for _,r in d[d.driver.ne('combined')&d.role.isin(['following','leading'])].iterrows():
        physical='CS' if ((r.driver=='spot_dominant')==(r.role=='leading')) else 'CP'
        ref=select(d,sample=r['sample'],period=r.period,driver=r.driver,model=r.model,scale=r.scale,role=physical)
        for key in ['n','ic','ic_lo','ic_hi']:
            delta=r[key]-ref[key];checks.append(dict(source='role_physical_identity',model=r.model,scale=r.scale,role=r.role,period=r.period,driver=r.driver,metric=key,diff=delta,passed=abs(delta)<1e-9))
    save(pd.DataFrame(checks),'checks/existing_IC_reconciliation.csv')
    assert all(q['passed'] for q in checks),[q for q in checks if not q['passed']][:10]
    O=pd.read_csv(BASE/'results/2026-12-06_oos2026_run/tables/pooled_metrics.csv',float_precision='round_trip')
    oc=[]
    for _,r in d[d['sample'].eq('2026')].iterrows():
        role={'CS':'spot_leg','CP':'perp_leg'}.get(r.role,r.role)
        refs=O[O.protocol.eq('A')&O.horizon.eq(5)&O.month.eq('ALL')&O.model.eq(r.model)&O.role.eq(role)&O.scale.eq(r.scale)&O.driver.eq(r.driver)]
        if len(refs)!=1:continue
        ref=refs.iloc[0]
        for key in ['n','ic']:
            delta=r[key]-ref[key];oc.append(dict(model=r.model,role=r.role,scale=r.scale,driver=r.driver,metric=key,diff=delta,passed=abs(delta)<1e-9))
    save(pd.DataFrame(oc),'checks/OOS_frozen_IC_reconciliation.csv');assert len(oc)>0 and all(q['passed'] for q in oc)
    # Upstream monthly file has two regime-split boundary months (62 rows).
    M=pd.read_csv(BASE/'results/2026-12-05_final23_models/tables/monthly_metrics.csv',float_precision='round_trip')
    monthly=read('monthly_IC.csv');monthly=monthly[monthly.bin_variable.eq('overall')];mc=[]
    for _,ref in M[M.model.isin(['T23','O23'])&M.horizon.eq(5)&M.role.isin(['following','leading'])].iterrows():
        period={'P0':'P1','P1':'P2','P2a':'P3','P2b':'P3','P2c':'P3'}[ref.period]
        got=select(monthly,sample='2021-2025',period=period,driver=ref.driver,role=ref.role,scale=ref.scale,model=ref.model,month=ref.month,bin_variable='overall')
        for key in ['n','ic']:
            delta=got[key]-ref[key];mc.append(dict(period=period,month=ref.month,model=ref.model,role=ref.role,scale=ref.scale,driver=ref.driver,metric=key,diff=delta,passed=abs(delta)<1e-9))
    save(pd.DataFrame(mc),'checks/monthly_upstream_reconciliation.csv');assert all(q['passed'] for q in mc)
    bg=[]
    for role in ['following','leading']:
        q=M[M.model.eq('T23')&M.horizon.eq(5)&M.scale.eq('norm')&M.driver.eq('combined')&M.role.eq(role)].sort_values(['month','period'])
        for label,v in [('upstream_62_regime_fragments',q),('upstream_first_fragment_per_month',q.drop_duplicates('month',keep='first')),('upstream_last_fragment_per_month',q.drop_duplicates('month',keep='last'))]:bg.append(dict(role=role,method=label,n_month_rows=len(v),ic=v.ic.mean()))
        value=select(read('overall_IC.csv'),sample='2021-2025',period='ALL',driver='combined',role=role,scale='norm',model='T23',ic_method='monthly_mean')
        bg.append(dict(role=role,method='recomputed_full_calendar_months',n_month_rows=60,ic=value.ic))
    save(pd.DataFrame(bg),'checks/background_monthly_mean_audit.csv')
    # All copied Table 3 rows retain their source numbers exactly, not rounded values.
    t=read('table3_legs_long.csv');tc=[]
    for _,r in t.iterrows():
        if 'exact copy' not in r.source:continue
        if r.source.startswith('C_'):
            ref=select(C,sample=r['sample'],model=r.model,target='cs' if r.role=='CS' else 'cp',scale=r.scale,subset=r.driver)
        else:ref=select(A,model=r.model,role=r.role,scale=r.scale,period='ALL',driver=r.driver)
        for key in ['ic','ic_lo','ic_hi']:
            tc.append(dict(sample=r['sample'],model=r.model,role=r.role,scale=r.scale,driver=r.driver,metric=key,diff=r[key]-ref[key],passed=r[key]==ref[key]))
    save(pd.DataFrame(tc),'checks/table3_exact_copy_reconciliation.csv');assert all(q['passed'] for q in tc)
def table_wide():
    t=collect('table',12);save(t,'tables/table3_legs_long.csv');rows=[]
    for sample,model in itertools.product(['2021-2025','2026'],MODELS):
        row=dict(sample=sample,model=model,source='; '.join(sorted(t[t['sample'].eq(sample)&t.model.eq(model)].source.unique())))
        for role,leg in [('CS','spot'),('CP','perp')]:
            for scale,driver,col in [('bps','combined',leg+'_bp'),('norm','combined',leg+'_norm'),('norm','spot_dominant',leg+'_norm_spot_led'),('norm','perp_dominant',leg+'_norm_perp_led')]:
                q=select(t,sample=sample,model=model,role=role,scale=scale,driver=driver)
                for suf in ['','_lo','_hi']:row[col+suf]=q['ic'+suf]
        rows.append(row)
    save(pd.DataFrame(rows),'tables/table3_legs.csv')
    save(pd.DataFrame({'model':MODELS,'label':LABELS,'row_order':range(1,len(MODELS)+1)}),'tables/table3_row_labels.csv')
def levels():
    d=read('normalized_description.csv');m=read('monthly_IC.csv');m=m[m.scale.eq('norm')&m.bin_variable.eq('overall')&m.model.eq('T23')]
    rows=[]
    for keys,q in m.groupby(['sample','period','driver','role']):
        q=q[q.included];rows.append(dict(zip(['sample','period','driver','role'],keys),n_months=len(q),sd_monthly_mean_actual=q.mean_actual.std(ddof=0),range_monthly_mean_actual=q.mean_actual.max()-q.mean_actual.min(),mean_monthly_mean_actual=q.mean_actual.mean(),sd_monthly_mean_prediction=q.mean_prediction.std(ddof=0),mean_monthly_ic=q.ic.mean()))
    save(pd.DataFrame(rows),'tables/normalized_level_variation.csv')
    # Monthly target distribution, including bin-specific SD, without retraining.
    # Monthly mean/IC sufficient diagnostics already accompany every core cell.
    pairs=[]
    for keys,q in d[d.model.eq('T23')&d.bin_variable.eq('D')&d.bin_scheme.eq('fixed')].groupby(['sample','period','driver','role']):
        q=q.sort_values('quartile');pairs.append(dict(zip(['sample','period','driver','role'],keys),min_bin_mean=q.mean_actual.min(),max_bin_mean=q.mean_actual.max(),range_bin_mean=q.mean_actual.max()-q.mean_actual.min(),q1_mean=q.mean_actual.iloc[0],q4_mean=q.mean_actual.iloc[-1],q1_sd=q.sd_actual.iloc[0],q4_sd=q.sd_actual.iloc[-1],q1_ic=q.ic.iloc[0],q4_ic=q.ic.iloc[-1]))
    save(pd.DataFrame(pairs),'tables/normalized_D_gradient.csv')
def fmt(r):return f'{r.ic:.3f} [{r.ic_lo:.3f}, {r.ic_hi:.3f}]'
def main():
    quota();t0=time.time();d=collect('core',48);monthly=collect('monthly',48);description=collect('description',48);co=collect('D_regressions',48)
    keys=['sample','period','driver','role','scale','model','bin_variable','bin_scheme','quartile','ic_method'];assert not d.duplicated(keys).any()
    save(d[d.bin_variable.eq('overall')],'tables/overall_IC.csv');save(d[d.bin_variable.isin(['D','z'])],'tables/binned_IC.csv');save(d[d.bin_variable.eq('D_residual')],'tables/D_residual_IC.csv')
    monthly=monthly.rename(columns={'days':'cell_days'})
    save(monthly,'tables/monthly_IC.csv');save(description,'tables/normalized_description.csv');save(co,'tables/D_regressions.csv')
    two=d[d.bin_variable.eq('overall')&d.driver.ne('combined')&d.role.isin(['following','leading'])].copy()
    two['leg']=np.where(two.driver.eq('spot_dominant')==two.role.eq('leading'),'spot','perp')
    save(two,'tables/two_by_two_IC.csv')
    save(collect('covariance',2),'tables/covariance_decomposition.csv');save(collect('cross_scale',2),'tables/cross_prediction_scaling.csv')
    cp=read('cutpoints.csv');old=pd.read_csv(BASE/'results/2026-12-06_pred_fall/tables/D_cutpoints.csv',float_precision='round_trip');new=cp[cp.variable.eq('D')&cp.scheme.eq('fixed')]
    cutcheck=pd.DataFrame({'quantile':old['quantile'].to_numpy(),'reference_D':old.D.to_numpy(),'used_D':new.cutpoint.to_numpy()});cutcheck['passed']=cutcheck.reference_D.eq(cutcheck.used_D)
    save(cutcheck,'checks/D_cutpoint_reconciliation.csv');assert cutcheck.passed.all()
    table_wide();paired();reconcile();levels()
    finite=np.isfinite(d.ic)
    allowed_missing=d.ic_method.eq('monthly_mean')&d.n_months_eligible.eq(0)
    assert (finite|allowed_missing).all(),d[~finite&~allowed_missing].to_string()
    assert (d.n>0).all() and len(d)==12960 and len(two)==240
    delivery=dict(core_rows=len(d),two_by_two_rows=len(two),table3_models=len(MODELS),table3_samples=2,table3_wide_rows=len(read('table3_legs.csv')),monthly_rows=len(monthly),missing_IC_no_eligible_months=int((~finite&allowed_missing).sum()),checks_passed=True,home_limit_bytes=9*1024**3)
    (OUT/'checks/delivery.json').write_text(json.dumps(delivery,indent=2))
    files=list((BASE/'code/scale_diag').glob('*.py'))+list((BASE/'code/scale_diag').glob('*.sbatch'))
    files.extend(BASE/'code'/p for p in ['pred_fall/compute.py','slopes_direct/run.py','role_lags/run.py','ols_groups/run.py','final23_models/common.py','final23_models/signal_wf_v9_original.py','referee_pkg1/common_ref.py','referee_pkg1/fit.py','referee_pkg1/evaluate_a.py'])
    (OUT/'checks/provenance.json').write_text(json.dumps(dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,sha256={str(p.relative_to(BASE)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},seconds=time.time()-t0,job=os.environ['SLURM_JOB_ID']),indent=2))
    print('DONE',len(d),len(monthly),len(description),time.time()-t0,flush=True)
if __name__=='__main__':
    assert os.environ.get('SLURM_JOB_ID');main()
