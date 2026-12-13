# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
from compute import *
import resource

def main():
    t0=time.perf_counter();tables=RES/'tables';checks=RES/'checks'
    summaries=[];costs=[]
    for h in [1,5]:
        for m in ['M0','M6']:
            for measure in ['target','L0','L1','L2','L5']:
                tag=f'h{h}_{m}_{measure}'
                summaries.append(pd.read_csv(tables/'parts'/f'{tag}_summary.csv',dtype={'theta':str,'group':str}))
                costs.append(pd.read_csv(tables/'parts'/f'{tag}_cost.csv',dtype={'theta':str,'group':str}))
    s=pd.concat(summaries,ignore_index=True);c=pd.concat(costs,ignore_index=True)
    assert not s.duplicated(['h','model','measure','group_type','group','theta']).any()
    csv(s,tables/'summary.csv');csv(c,tables/'above_cost.csv')
    csv(s[(s.h==5)&(s.measure=='L1')&(s.group_type=='all')],tables/'headline_h5_L1.csv')
    csv(s[(s.group_type.isin(['period','fee_segment']))],tables/'period_means.csv')
    csv(c[c.n>=1000],tables/'n1000_cost_comparison.csv')
    events=pd.concat([read(OUT/'monthly'/f'{mo}.parquet') for mo in MONTHS],ignore_index=True)
    d=events[events.h==5];ds=[]
    for label,z in [('all',d)]+[(str(y),d[d.month.str.startswith(str(y))]) for y in range(2021,2026)]:
        D=z.D.to_numpy();r=dict(year=label,n=len(D),mean_D=D.mean())
        for q in [0,.1,.25,.5,.75,.9,.95,.99,1]:r['D_q'+str(int(q*100))]=np.quantile(D,q)
        ds.append(r)
    csv(pd.DataFrame(ds),tables/'D_quantiles.csv')
    ds=[]
    for kind,label,mask in groups(d):
        dd=d.loc[mask,'D'].to_numpy()
        if not len(dd):continue
        for cost in COSTS:ds.append(dict(group_type=kind,group=label,n=len(dd),cost_bp=cost,D_ge_cost_n=int((dd>=cost).sum()),D_ge_cost_share=float(np.mean(dd>=cost))))
    csv(pd.DataFrame(ds),tables/'D_above_cost.csv')
    refs=[]
    for h in [1,5]:
        sub=events[events.h==h]
        for measure in ['target','L0','L1','L2','L5']:
            for kind,label,mask in groups(sub):
                z=sub[mask];v=z['g_'+measure].to_numpy();ok=np.isfinite(v);v=v[ok]
                if not len(v):continue
                # Exactly ceil(10% n), sorted realized outcomes; explicit ex-post reference.
                topn=math.ceil(.1*len(v));top=np.sort(v)[-topn:]
                refs.append(dict(h=h,measure=measure,group_type=kind,group=label,n=len(v),top10_n=topn,top10_mean=float(top.mean()),top10_min=float(top.min()),g_gt_D_share=float(np.mean(v>z.D.to_numpy()[ok])),mean_g=float(v.mean())))
    csv(pd.DataFrame(refs),tables/'oracle_and_overshoot.csv')
    scenarios=pd.DataFrame([
        dict(scenario='retail_outside',cost_bp=28.,spot_taker_bp=10.,perp_taker_bp=4.,confidence='early spot low; later documented rows high',coverage='2021 to zero start, and 2023-03-22 to 2023-06-01; early continuity conditional; later perpetual UNKNOWN'),
        dict(scenario='retail_zero',cost_bp=8.,spot_taker_bp=0.,perp_taker_bp=4.,confidence='high',coverage='2022-07-08 14:00 UTC to 2023-03-22 00:00 UTC'),
        dict(scenario='VIP9_outside',cost_bp=11.4,spot_taker_bp=4.,perp_taker_bp=1.7,confidence='early spot low; later documented rows high',coverage='task reference 2021-01 to 2022-06 inclusive; early continuity conditional; later VIP perpetual UNKNOWN'),
        dict(scenario='VIP9_zero',cost_bp=3.4,spot_taker_bp=0.,perp_taker_bp=1.7,confidence='high',coverage='2022-07-08 14:00 UTC to 2023-03-22 00:00 UTC')])
    assert np.allclose(scenarios.cost_bp,2*(scenarios.spot_taker_bp+scenarios.perp_taker_bp),atol=1e-12)
    csv(scenarios,tables/'cost_scenarios.csv')
    # Explicitly retain UNKNOWN on periods extending beyond a documented fee interval.
    pm=s[(s.group_type.isin(['period','fee_segment']))].copy()
    pm['retail_dated_cost_bp']=pm.group.map({'P0':'28 (early continuity conditional)','P1':'mixed: 28 for first 14h, then 8','P2a':'28 until 2023-06-01; then UNKNOWN','P2b':'UNKNOWN','P2c':'UNKNOWN','early_conditional':'28 (conditional)','pre_zero_documented':'28','zero_fee':'8','post_zero_documented':'28','later_unknown':'UNKNOWN'})
    pm['VIP9_dated_cost_bp']=pm.group.map({'P0':'11.4 task reference through 2022-06; early conditional','P1':'mixed: outside reference for first 14h, then 3.4','P2a':'outside specified VIP9 reference / UNKNOWN','P2b':'UNKNOWN','P2c':'UNKNOWN','early_conditional':'11.4 (conditional)','pre_zero_documented':'11.4 reference through 2022-06','zero_fee':'3.4','post_zero_documented':'outside specified VIP9 reference','later_unknown':'UNKNOWN'})
    for cc in COSTS:pm[f'reference_cost_{cc:g}_bp']=cc
    csv(pm,tables/'period_cost_side_by_side.csv')
    # Two naive complete cells from event rows, independent of daily sufficient statistics.
    audit=[]
    for model,theta in [('M0','all'),('M6','1')]:
        vals=[];dd=d
        for row in dd.itertuples(index=False):
            v=float(row.g_L1);xx=float(getattr(row,'x_'+model))
            if math.isfinite(v) and (theta=='all' or xx>=float(theta)):vals.append(v)
        vals.sort();n=len(vals);median=vals[n//2] if n%2 else (vals[n//2-1]+vals[n//2])/2
        rr=s[(s.h==5)&(s.model==model)&(s.measure=='L1')&(s.group_type=='all')&(s.theta==theta)].iloc[0]
        for metric,value in [('mean_g',math.fsum(vals)/n),('median_g',median),('positive_share',sum(x>0 for x in vals)/n),('n',n)]:
            err=abs(float(rr[metric])-value);audit.append(dict(model=model,theta=theta,metric=metric,naive=value,reported=float(rr[metric]),error=err,passed=err<1e-9));assert err<1e-9
    csv(pd.DataFrame(audit),checks/'independent_two_cells.csv')
    # Hand-computable sign cases: same repair has positive P&L under both signs.
    sign_checks=[]
    for sign,se,pe,sx,px in [(1,100.,100.,100.01,99.99),(-1,100.,100.,99.99,100.01)]:
        actual=sign*((sx-se)/se-(px-pe)/pe)*1e4;expected=2.
        sign_checks.append(dict(sign=sign,S_entry=se,P_entry=pe,S_exit=sx,P_exit=px,manual_bp=expected,computed_bp=actual,error=abs(actual-expected),passed=abs(actual-expected)<1e-9))
    csv(pd.DataFrame(sign_checks),checks/'sign_hand_checks.csv')
    qc=[];manifest=[]
    for mo in MONTHS:
        obj=json.loads((checks/f'{mo}.json').read_text());assert obj['causal_pass'];manifest+=obj['input_paths']
        for r in obj['qc']:qc.append({'month':mo,**r})
    qc=pd.DataFrame(qc);csv(qc,checks/'monthly_acceptance.csv')
    assert qc.loc[qc.check!='L0_simple_vs_target_original_tolerance','pass'].all()
    assert not qc.loc[qc.check=='L0_simple_vs_target_original_tolerance','pass'].all()
    manifest=sorted(set(manifest));assert not any('/2026-' in p for p in manifest)
    (checks/'input_manifest.txt').write_text('\n'.join(manifest)+'\n')
    reconciliation=[]
    for h in [1,5]:
        for measure in ['L0','L1','L2','L5']:
            z=events[events.h==h];n=len(z);good=int(np.isfinite(z['g_'+measure]).sum());no=int(z['no_entry_'+measure].sum());boundary=int(z['boundary_'+measure].sum())
            assert good+no+boundary==n
            reconciliation.append(dict(h=h,measure=measure,n=n,observed=good,no_entry=no,boundary=boundary,passed=good+no+boundary==n))
    csv(pd.DataFrame(reconciliation),checks/'latency_counts.csv')
    meta={'months':60,'n_events_per_h':len(d),'storage_bytes_monthly':sum(p.stat().st_size for p in (OUT/'monthly').glob('*.parquet')),'independent_max_error':max(r['error'] for r in audit),'sign_max_error':max(r['error'] for r in sign_checks),'prediction_sum_max_error':float(qc.loc[qc.check=='prediction_sum','max_abs_error'].max()),'L0_simple_target_max_error':float(qc.loc[qc.check=='L0_simple_vs_target_original_tolerance','max_abs_error'].max()),'L0_log_target_max_error':float(qc.loc[qc.check=='L0_log_vs_target','max_abs_error'].max()),'conversion_residual_max_error':float(qc.loc[qc.check=='simple_log_conversion_residual','max_abs_error'].max()),'causal_pass':True,'no_2026_pass':True,'mean_exceeds_any_cost_n1000_all_scope':int(c.mean_exceeds_cost_n1000.sum()),'main_L1_n1000_exceedances':int(c[(c.h==5)&(c.measure=='L1')&(c.group_type=='all')].mean_exceeds_cost_n1000.sum()),'wall_s':time.perf_counter()-t0}
    dump(checks/'acceptance.json',meta)
    csv(pd.DataFrame([meta]),tables/'acceptance_numbers.csv')
    print(json.dumps(meta,indent=2),flush=True)

if __name__=='__main__':main()
