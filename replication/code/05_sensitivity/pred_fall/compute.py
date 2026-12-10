"""Frozen predictions only. All numerical execution must be under Slurm."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import os, sys, json, time, resource
from pathlib import Path
import numpy as np
import pandas as pd

BASE=Path(_fin_config.resolve('repo', ''))
ROOT=Path(_fin_config.resolve('data', 'derived/signal_dataset_v1'))
OUT=BASE/'results/2026-12-06_pred_fall'
GROUPS=['spot_dominant','perp_dominant']
PERIODS={'P1':('2021-01-01','2022-07-08'),'P2':('2022-07-08','2023-03-22'),'P3a':('2023-03-22','2024-01-01'),'P3b':('2024-01-01','2025-01-01'),'P3c':('2025-01-01','2026-01-01'),'2026':('2026-01-01','2026-12-01'),'2021-2024':('2021-01-01','2025-01-01')}
ALIASES={'P1':'P0','P2':'P1','P3a':'P2a','P3b':'P2b','P3c':'P2c'}
SEED=20261752
B=9999
SOURCES=[]
def save(df,name):
    with (OUT/'tables'/name).open('x') as f: df.to_csv(f,index=False,float_format='%.17g')
def read(path,columns=None):
    SOURCES.append(dict(path=str(path),bytes=path.stat().st_size,mtime_ns=path.stat().st_mtime_ns))
    return pd.read_parquet(path,columns=columns)
def load(month):
    p=ROOT/('wf_v21_final23/tasks' if month<'2026' else 'wf_v30_oos2026/A/signal')/(f'{month}_h5_trees.parquet' if month<'2026' else f'{month}_h5.parquet')
    cols=['event_id','month','day','driver','D','start']+[f'Y_c{a}_bps{s}' for a in 'sp' for s in ['_actual','__frozen__T23']]
    d=read(p,cols);raw=len(d);d=d[d.driver.isin(GROUPS)].copy()
    d.day=d.day.astype(str)
    for a,leg in [('s','spot'),('p','perp')]:
        d['y_'+leg]=d[f'Y_c{a}_bps_actual'].astype(float)
        d['x_'+leg]=d[f'Y_c{a}_bps__frozen__T23'].astype(float)
    spot=d.driver.eq('spot_dominant')
    for role,sel in [('leading',spot),('following',~spot)]:
        for v in ['x','y']:d[v+'_'+role]=np.where(sel,d[v+'_spot'],d[v+'_perp'])
    assert d.event_id.is_unique and np.isfinite(d[['D']+[v+'_'+r for v in ['x','y'] for r in ['spot','perp','leading','following']]]).all().all()
    print('LOAD',month,raw,len(d),flush=True)
    return d,dict(month=month,raw_n=raw,excluded_n=raw-len(d),n=len(d))
def corr(a):
    n,x,y,xx,yy,xy=np.moveaxis(a,-1,0)
    return (xy-x*y/n)/np.sqrt((xx-x*x/n)*(yy-y*y/n))
def daily(d,role,days=None):
    if days is None:days=np.sort(d.day.unique())
    ix=pd.Index(days).get_indexer(d.day);assert (ix>=0).all()
    x=d['x_'+role].to_numpy();y=d['y_'+role].to_numpy()
    return np.column_stack([np.bincount(ix,weights=v,minlength=len(days)) for v in [np.ones(len(d)),x,y,x*x,y*y,x*y]])
def draws(a,rng=None):
    nd=len(a);L=min(7,nd);nb=(nd+L-1)//L;rng=np.random.default_rng(SEED) if rng is None else rng;out=[]
    for k in range(0,B,128):
        starts=rng.integers(0,nd-L+1,(min(128,B-k),nb))
        ix=(starts[:,:,None]+np.arange(L)).reshape(len(starts),-1)[:,:nd]
        out.append(a[ix].sum(1))
    return np.concatenate(out)
def ci(x):return dict(zip(['lo','hi'],np.quantile(x,[.025,.975])))
def metrics(d,label,roles):
    rows=[];days=np.sort(d.day.unique())
    for group in ['combined']+GROUPS:
        z=d if group=='combined' else d[d.driver.eq(group)]
        ns=daily(z,roles[0],days)[:,0];den=daily(d,roles[0],days)[:,0]
        share_ci=ci(draws(ns[:,None])[:,0]/draws(den[:,None])[:,0])
        for role in roles:
            a=daily(z,role,days);point=float(corr(a.sum(0)));boot=corr(draws(a));lim=ci(boot)
            leading=1. if role=='leading' else 0. if role=='following' else float(z.driver.eq('spot_dominant' if role=='spot' else 'perp_dominant').mean())
            rows.append(dict(sample=label,group=group,leg=role,n=len(z),period_n=len(d),event_share=len(z)/len(d),event_share_lo=share_ci['lo'],event_share_hi=share_ci['hi'],leading_share=leading,following_share=1-leading,ic=point,ic_lo=lim['lo'],ic_hi=lim['hi'],n_days=len(days),block_days=7,reps=B,seed=SEED))
    return pd.DataFrame(rows)
def reconciliation(df,pilot=False):
    rows=[]
    for source,roles in [('legs_metrics.csv',{'spot':'spot_leg','perp':'perp_leg'}),('period_metrics.csv',{'leading':'leading','following':'following'})]:
        ref=pd.read_csv(BASE/'results/2026-12-05_final23_models/tables'/('monthly_metrics.csv' if pilot and source=='period_metrics.csv' else source))
        ref=ref[(ref.model=='T23')&(ref.horizon==5)&(ref.scale=='bps')&(ref.driver=='combined')]
        for _,r in df[df.group.eq('combined')&df.leg.isin(roles)].iterrows():
            if pilot:
                if source=='legs_metrics.csv':continue
                z=ref[(ref.month==r['sample'])&(ref.role==roles[r.leg])]
            else:
                if r['sample'] not in ALIASES:continue
                z=ref[(ref.period==ALIASES[r['sample']])&(ref.month=='ALL')&(ref.role==roles[r.leg])]
            assert len(z)==1,(source,r['sample'],r.leg,len(z))
            q=z.iloc[0];delta=r.ic-q.ic
            rows.append(dict(source=source,sample=r['sample'],leg=r.leg,n=r.n,reference_n=q.n,n_diff=r.n-q.n,ic=r.ic,reference_ic=q.ic,ic_diff=delta,passed=abs(delta)<=1e-9 and r.n==q.n))
    result=pd.DataFrame(rows);save(result,'pilot_reconciliation.csv' if pilot else 'reconciliation.csv')
    assert result.passed.all(),result.to_string()
    return result
def E(d,pilot):
    rows=[];audit=[]
    months=['2022-03'] if pilot else pd.period_range('2021-01','2023-12',freq='M').astype(str).tolist()
    frames=[]
    for m in months:
        for g in GROUPS:
            p=ROOT/('wf_v8_spot_dom' if g=='spot_dominant' else 'wf_v8_perp_dom')/'tasks'/f'{m}_h5_main_preds.parquet'
            q=read(p,['event_id','Y_cs_bps_actual','Y_cs_bps_L0','Y_cs_bps_B1s_own','Y_cs_bps_B1s'])
            z=d[d.month.eq(m)&d.driver.eq(g)]
            assert set(q.event_id)==set(z.event_id),(m,g,'E event-set mismatch',len(q),len(z))
            q=q.merge(z[['event_id','day','driver','y_spot']],on='event_id',validate='one_to_one')
            err=float(abs(q.Y_cs_bps_actual-q.y_spot).max())
            # Legacy float32 serialization may differ from final23 float64 targets.
            audit.append(dict(month=m,group=g,n=len(q),tree_n=len(z),event_set_equal=True,target_max_abs_diff=err))
            frames.append(q)
    e=pd.concat(frames,ignore_index=True)
    for label,(lo,hi) in ({'2022-03':('2022-03-01','2022-04-01')} if pilot else {k:PERIODS[k] for k in ['P1','P2','P3a']}).items():
        for g in GROUPS:
            q=e[e.day.ge(lo)&e.day.lt(hi)&e.driver.eq(g)];y=q.Y_cs_bps_actual.to_numpy()
            s={k:float(np.square(y-q['Y_cs_bps_'+k].to_numpy()).sum()) for k in ['L0','B1s_own','B1s']}
            rows.append(dict(sample=label,group=g,n=len(q),sse_L0=s['L0'],sse_own=s['B1s_own'],sse_both=s['B1s'],own_extra_r2_pp=100*(s['L0']-s['B1s_own'])/s['L0'],cross_increment_r2_pp=100*(s['B1s_own']-s['B1s'])/s['L0'],both_extra_r2_pp=100*(s['L0']-s['B1s'])/s['L0']))
    result=pd.DataFrame(rows);save(pd.DataFrame(audit),'pilot_E_event_audit.csv' if pilot else 'E_event_audit.csv');save(result,'pilot_E.csv' if pilot else 'E_ols.csv')
    if not pilot:
        ref=pd.read_csv(BASE/'results/2026-12-05_rerun23_lead_stability/tables/A_period_r2.csv')
        ref=ref[(ref.feature_set=='legacy')&(ref.version=='B')&(ref.horizon==5)&(ref.target_scale=='bps')&(ref.period_scheme=='paper5')]
        result['period']=result['sample'].map(ALIASES)
        z=result.merge(ref[['period','subset','n','inc_spot']],left_on=['period','group'],right_on=['period','subset'],suffixes=('','_reference'),validate='one_to_one')
        assert len(z)==6
        z['diff']=z.cross_increment_r2_pp-z.inc_spot;z['passed']=(z['diff'].abs()<=1e-9)&z.n.eq(z.n_reference)
        save(z,'E_reconciliation.csv');assert z.passed.all()
def decomposition(d,independent=False):
    rows=[]
    rng=np.random.default_rng(SEED) if independent else None
    for role in ['leading','following']:
        def stats(z):
            days=np.sort(z.day.unique());a=np.stack([daily(z[z.driver.eq(g)],role,days) for g in GROUPS],axis=1)
            return a.sum(0),draws(a,rng)
        base=d[d.day.lt('2025-01-01')];a,ab=stats(base)
        w=a[:,0]/a[:,0].sum();wb=ab[:,:,0]/ab[:,:,0].sum(1)[:,None]
        for period in ['P3c','2026']:
            lo,hi=PERIODS[period];z=d[d.day.ge(lo)&d.day.lt(hi)];b,bb=stats(z)
            def fixed(m,weights):return corr((m/m[...,0,None]*weights[...,None]).sum(-2))
            baseline=corr(a.sum(0));current=corr(b.sum(0));counter=fixed(b,w)
            baseline_b=corr(ab.sum(1));current_b=corr(bb.sum(1));counter_b=fixed(bb,wb)
            vals={'baseline_ic':(baseline,baseline_b),'current_ic':(current,current_b),'fixed_composition_ic':(counter,counter_b),'total_change':(current-baseline,current_b-baseline_b),'within_change':(counter-baseline,counter_b-baseline_b),'composition_change':(current-counter,current_b-counter_b)}
            for statistic,(point,boot) in vals.items():
                limits=ci(boot);rows.append(dict(sample=period,leg=role,statistic=statistic,value=point,lo=limits['lo'],hi=limits['hi'],baseline_n=len(base),current_n=len(z),fixed_spot_share=w[0],block_days=7,reps=B,seed=SEED))
            assert abs((counter-baseline)+(current-counter)-(current-baseline))<1e-12
    save(pd.DataFrame(rows),'C_decomposition_independent.csv' if independent else 'C_decomposition.csv')
def main():
    assert os.environ.get('SLURM_JOB_ID'),'Slurm required'
    t=time.perf_counter();pilot=sys.argv[1]=='pilot'
    if not pilot:assert pd.read_csv(OUT/'tables/pilot_reconciliation.csv').passed.all()
    months=['2022-03'] if pilot else pd.period_range('2021-01','2026-11',freq='M').astype(str).tolist()
    frames=[];counts=[]
    for m in months:
        f,c=load(m);frames.append(f);counts.append(c)
    d=pd.concat(frames,ignore_index=True);assert d.event_id.is_unique
    save(pd.DataFrame(counts),'pilot_counts.csv' if pilot else 'event_counts.csv')
    if pilot:
        result=metrics(d,'2022-03',['spot','perp','leading','following']);save(result,'pilot_metrics.csv');rec=reconciliation(result,True);E(d,True)
    else:
        result=pd.concat([metrics(d[d.day.ge(lo)&d.day.lt(hi)],label,['spot','perp','leading','following']) for label,(lo,hi) in PERIODS.items()],ignore_index=True)
        save(result[result.leg.isin(['spot','perp'])],'AB_period_market_ic.csv');save(result[result.leg.isin(['leading','following'])],'C_period_role_ic.csv');rec=reconciliation(result)
        monthly=pd.concat([metrics(d[d.month.eq(m)],m,['spot','perp']) for m in pd.period_range('2022-03','2023-08',freq='M').astype(str)],ignore_index=True);save(monthly,'A_monthly_market_ic.csv')
        checks=[]
        for (s,r),q in pd.concat([result,monthly]).groupby(['sample','leg']):
            total=int(q[q.group.eq('combined')].n.iloc[0]);parts=int(q[q.group.ne('combined')].n.sum());checks.append(dict(sample=s,leg=r,total_n=total,group_sum_n=parts,diff=parts-total,passed=parts==total))
        save(pd.DataFrame(checks),'count_checks.csv');assert all(x['passed'] for x in checks)
        cuts=d.D.quantile([.25,.5,.75]).to_numpy();save(pd.DataFrame({'quantile':[.25,.5,.75],'D':cuts}),'D_cutpoints.csv')
        d['D_quartile']=np.searchsorted(cuts,d.D.to_numpy(),side='left')+1;rows=[]
        for label in ['P1','P2','P3a']:
            lo,hi=PERIODS[label];z=d[d.day.ge(lo)&d.day.lt(hi)]
            for quartile,q in z.groupby('D_quartile'):rows.append(dict(sample=label,D_quartile=quartile,n=len(q),event_share=len(q)/len(z),ic=np.corrcoef(q.x_spot,q.y_spot)[0,1]))
        save(pd.DataFrame(rows),'D_size_quartile_ic.csv');decomposition(d);E(d,False)
    manifest=dict(mode='pilot' if pilot else 'full',job_id=os.environ['SLURM_JOB_ID'],n=len(d),reconciliation_checks=len(rec),max_abs_ic_diff=float(rec.ic_diff.abs().max()),elapsed_s=time.perf_counter()-t,peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,sources=SOURCES)
    with (OUT/('pilot_manifest.json' if pilot else 'full_manifest.json')).open('x') as f:json.dump(manifest,f,indent=2)
    print(json.dumps({k:v for k,v in manifest.items() if k!='sources'}),flush=True)
if __name__=='__main__':main()
