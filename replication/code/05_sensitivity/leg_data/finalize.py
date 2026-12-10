"""Validate all Slurm parts and publish manuscript-ready CSVs, without model fitting."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
from run import *

KEYS=['sample','period','month','driver','role','scale','model']

def export(d,name):
    assert not d.duplicated(KEYS).any()
    save(d,'tables/'+name+'_long.csv')
    # One paper row per sample/period/scale/model, physical legs side by side.
    keys=['sample','period','month','driver','scale','model']
    vals=['n','days','ic','ic_lo','ic_hi','rank_ic','rank_ic_lo','rank_ic_hi',
          'r2_centered','r2_centered_lo','r2_centered_hi',
          'quintile_spread','quintile_spread_lo','quintile_spread_hi',
          'hit_rate','hit_rate_lo','hit_rate_hi']
    w=d.pivot(index=keys,columns='role',values=vals)
    w.columns=[role+'_'+metric for metric,role in w.columns]
    w=w.reset_index()[keys+[role+'_'+metric for role in LEGS for metric in vals]]
    w=w.sort_values(keys,key=lambda s:s.map({'O23':0,'T23':1,'N23':2}) if s.name=='model' else s)
    save(w,'tables/'+name+'_wide.csv')
    # Metric-wise tidy form for plotting without parsing column names.
    ids=[c for c in d if c not in COLS and c not in ['sse']]
    tidy=[]
    for metric in METRICS:
        q=d[ids].copy();q['metric']=metric
        q['value']=d[metric];q['lo']=d[metric+'_lo'];q['hi']=d[metric+'_hi']
        q['unit']=np.where(q.scale.eq('bps'),'bp','return / D') if metric=='quintile_spread' else 'unitless'
        tidy.append(q)
    save(pd.concat(tidy,ignore_index=True),'tables/'+name+'_tidy.csv')

def main():
    quota();t=time.time()
    for m in MONTHS:assert (OUT/'parts'/('month_'+m+'.csv')).exists(),m
    for p in PERIODS:assert (OUT/'parts'/('period_'+p+'.csv')).exists(),p
    periods=pd.concat([readcsv(OUT/'parts'/('period_'+p+'.csv')) for p in PERIODS],ignore_index=True)
    monthly=pd.concat([readcsv(OUT/'parts'/('month_'+m+'.csv')) for m in MONTHS],ignore_index=True)
    two=pd.concat([readcsv(p) for p in sorted((OUT/'parts').glob('two_*.csv'))],ignore_index=True)
    assert len(periods)==96 and len(monthly)==568 and len(two)==80
    assert periods.loc[periods.period.eq('ALL'),'n'].eq(1549010).all()
    export(periods[periods.period.isin(['ALL','OOS2026'])].copy(),'table2_legs')
    export(periods[~periods.period.eq('ALL')&periods.model.isin(['O23','T23'])].copy(),'period_legs')
    export(monthly,'monthly_legs')
    export(two,'two_by_two_legs')
    export(periods,'all_period_models_legs')
    # Check that exported source cells round-trip to the same binary64 values.
    old=readcsv(BASE/'results/2026-12-05_final23_models/tables/legs_metrics.csv')
    preserved=[]
    exported=readcsv(OUT/'tables/all_period_models_legs_long.csv')
    for _,r in exported.iterrows():
        if r.period not in OLD_PERIOD:continue
        ref=old[old.horizon.eq(5)&old.period.eq(OLD_PERIOD[r.period])&old.role.eq(r.role)&old.scale.eq(r.scale)&old.model.eq(r.model)].iloc[0]
        for metric in COLS+['n','block_days','reps','seed','sse']:
            preserved.append(dict(source='legs_metrics.csv',period=r.period,role=r.role,scale=r.scale,model=r.model,metric=metric,value=r[metric],reference=ref[metric],passed=bool(r[metric]==ref[metric])))
    sc=readcsv(BASE/'results/2026-12-08_scale_diag/tables/two_by_two_IC.csv')
    exported=readcsv(OUT/'tables/two_by_two_legs_long.csv')
    for _,r in exported.iterrows():
        role='leading' if (r.role=='spot_leg')==(r.driver=='spot_dominant') else 'following'
        ref=sc[sc.period.eq(r.period)&sc.driver.eq(r.driver)&sc.role.eq(role)&sc.scale.eq(r.scale)&sc.model.eq(r.model)&sc.ic_method.eq('pooled')].iloc[0]
        for metric in ['ic','ic_lo','ic_hi']:
            preserved.append(dict(source='two_by_two_IC.csv',period=r.period,driver=r.driver,role=r.role,scale=r.scale,model=r.model,metric=metric,value=r[metric],reference=ref[metric],passed=bool(r[metric]==ref[metric])))
    save(pd.DataFrame(preserved),'checks/exact_copy_roundtrip.csv')
    assert all(r['passed'] for r in preserved)
    recalc=pd.concat([readcsv(p) for p in sorted((OUT/'checks').glob('recalculate_*.csv'))],ignore_index=True)
    save(recalc,'checks/event_recalculation.csv');assert recalc.passed.all()
    identities=pd.concat([readcsv(p) for p in sorted((OUT/'checks').glob('identity_*.csv'))],ignore_index=True)
    # The requested 2x2 tables only use OLS/trees; also validate the NN's aliases.
    nn_identities=[]
    for sample in ['2021-2025','2026']:
        raw,_=load([m for m in MONTHS if (m<'2026')==(sample=='2021-2025')])
        for period in (['ALL','P1','P2','P3'] if sample=='2021-2025' else ['OOS2026']):
            lo,hi=PERIODS[period]
            for driver in ['spot_dominant','perp_dominant']:
                q=raw[raw.day.ge(lo)&raw.day.lt(hi)&raw.driver.eq(driver)]
                for role in LEGS:
                    mapped='leading' if (role=='spot_leg')==(driver=='spot_dominant') else 'following'
                    for scale in ['bps','norm']:
                        meta=metadata(q,role,scale,'N23',period,driver)
                        y=arrays(q,role,scale);x=arrays(q,role,scale,'N23')
                        ry=role_arrays(q,mapped,scale);rx=role_arrays(q,mapped,scale,'N23')
                        nn_identities.append(dict(**meta,mapped_role=mapped,n=len(q),actual_array_equal=np.array_equal(y,ry),prediction_array_equal=np.array_equal(x,rx),ic_difference=np.corrcoef(x,y)[0,1]-np.corrcoef(rx,ry)[0,1],passed=np.array_equal(y,ry) and np.array_equal(x,rx)))
        del q,raw
    identities=pd.concat([identities,pd.DataFrame(nn_identities)],ignore_index=True)
    save(identities,'checks/leg_role_identity.csv');assert identities.passed.all()
    # Natural-month n must equal the sum of both legacy regime-month segments.
    oldmonth=readcsv(BASE/'results/2026-12-05_final23_models/tables/monthly_metrics.csv')
    oldmonth=oldmonth[oldmonth.horizon.eq(5)&oldmonth.driver.eq('combined')&oldmonth.role.eq('following')]
    newmonth=readcsv(BASE/'results/2026-12-06_oos2026_run/tables/monthly_metrics_2026-01_2026-11.csv')
    newmonth=newmonth[newmonth.protocol.eq('A')&newmonth.horizon.eq(5)&newmonth.driver.eq('combined')&newmonth.role.eq('following')]
    coverage=[]
    for _,r in monthly.iterrows():
        q=(oldmonth if r.month<'2026' else newmonth)
        q=q[q.month.eq(r.month)&q.model.eq(r.model)&q.scale.eq(r.scale)]
        coverage.append(dict(month=r.month,role=r.role,scale=r.scale,model=r.model,n=r.n,legacy_segment_count=len(q),legacy_n=q.n.sum(),passed=bool(r.n==q.n.sum())))
    save(pd.DataFrame(coverage),'checks/natural_month_coverage.csv');assert all(r['passed'] for r in coverage)
    # The source table3 itself sometimes uses a different IC draw seed from protocol A.
    table3=readcsv(BASE/'results/2026-12-08_scale_diag/tables/table3_legs.csv')
    tref=[];comparison=[]
    for _,r in periods[periods.period.isin(['ALL','OOS2026'])].iterrows():
        s=table3[table3['sample'].eq(str(r['sample']))&table3.model.eq(r.model)].iloc[0]
        pre=r.leg+('_bp' if r.scale=='bps' else '_norm')
        rr=r.to_dict()
        for metric,suffix in [('ic',''),('ic_lo','_lo'),('ic_hi','_hi')]:
            rr[metric]=s[pre+suffix]
            comparison.append(dict(sample=r['sample'],role=r.role,scale=r.scale,model=r.model,metric=metric,primary=r[metric],scale_reference=s[pre+suffix],delta=r[metric]-s[pre+suffix],bitwise_equal=bool(r[metric]==s[pre+suffix]),point_passed=bool(abs(r[metric]-s[pre+suffix])<1e-10) if metric=='ic' else True,reason='2026 protocol A seed=20261256; scale seed=20261554' if r['sample']=='2026' else 'source summation order; source values retained separately'))
        rr['source']='table3_legs.csv exact IC copy; other metrics from primary table'
        rr['ic_seed']=20261554
        tref.append(rr)
    export(pd.DataFrame(tref),'table2_scale_reference')
    save(pd.DataFrame(comparison),'checks/table3_primary_comparison.csv')
    assert all(r['point_passed'] for r in comparison)
    # Exact preservation of the table3 alternate export.
    alternate=readcsv(OUT/'tables/table2_scale_reference_long.csv')
    table3_exact=[]
    for _,r in alternate.iterrows():
        s=table3[table3['sample'].eq(str(r['sample']))&table3.model.eq(r.model)].iloc[0]
        pre=r.leg+('_bp' if r.scale=='bps' else '_norm')
        for metric,suffix in [('ic',''),('ic_lo','_lo'),('ic_hi','_hi')]:
            table3_exact.append(dict(sample=r['sample'],role=r.role,scale=r.scale,model=r.model,metric=metric,value=r[metric],reference=s[pre+suffix],passed=bool(r[metric]==s[pre+suffix])))
            assert r[metric]==s[pre+suffix]
    save(pd.DataFrame(table3_exact),'checks/table3_exact_copy_roundtrip.csv')
    manifest=pd.concat([readcsv(p) for p in sorted((OUT/'checks').glob('inputs_*.csv'))],ignore_index=True).drop_duplicates('path')
    manifest['exists_unchanged']=[Path(r.path).stat().st_size==r.bytes and Path(r.path).stat().st_mtime_ns==r.mtime_ns for _,r in manifest.iterrows()]
    # mtime_ns is an integer >2**53; pandas must retain its integer dtype.
    assert manifest.exists_unchanged.all()
    save(manifest,'checks/input_manifest.csv')
    times=[json.loads(p.read_text()) for p in (OUT/'checks').glob('timing_*.json')]
    sourcepaths=[BASE/'results/2026-12-05_final23_models/tables/legs_metrics.csv',BASE/'results/2026-12-05_final23_models/tables/monthly_metrics.csv',BASE/'results/2026-12-08_scale_diag/tables/table3_legs.csv',BASE/'results/2026-12-08_scale_diag/tables/two_by_two_IC.csv',BASE/'results/2026-12-06_oos2026_run/tables/pooled_metrics.csv']
    save(pd.DataFrame([dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in sourcepaths]),'checks/reference_hashes.csv')
    summary=dict(period_rows=len(periods),monthly_rows=len(monthly),two_by_two_rows=len(two),exact_copy_checks=len(preserved),numerical_checks=len(recalc),identity_checks=len(identities),event_recalculation_max_abs_error=float(recalc.delta.abs().max()),months=len(MONTHS),oos_n=int(periods.loc[periods.period.eq('OOS2026'),'n'].iloc[0]),all_n=1549010,task_seconds_total=sum(r['seconds'] for r in times),task_seconds_max=max(r['seconds'] for r in times),maxrss_mb=max(r['maxrss_mb'] for r in times),home_bytes=quota(),merge_seconds=time.time()-t,merge_maxrss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,slurm_jobs=sorted(set(r['job'] for r in times)))
    summary.update(table3_exact_copy_checks=len(table3_exact),table3_point_max_abs_difference=max(abs(r['delta']) for r in comparison if r['metric']=='ic'),table3_CI_max_abs_difference=max(abs(r['delta']) for r in comparison if r['metric']!='ic'))
    (OUT/'checks/summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))

if __name__=='__main__':
    assert os.environ.get('SLURM_JOB_ID'),'Slurm required'
    main()
