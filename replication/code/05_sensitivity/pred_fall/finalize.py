"""Frozen predictions only; run numerical work inside Slurm."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import analytic as _parity
"""Correct SSE accumulation, verify acceptance and write the requested README."""
import os,json,hashlib
import numpy as np
import pandas as pd
from compute import ROOT,BASE,OUT,PERIODS,ALIASES,GROUPS,save,read,SOURCES
assert os.environ.get('SLURM_JOB_ID')
T=OUT/'tables'
def table(name):return pd.read_csv(T/name)
recovered=table('E_recovered_all_events.csv');checks=table('E_recovery_all_checks.csv')
assert checks.within_float32_ulp_or_analytic.all() and checks.saved_predictions_unchanged.all()
assert len(recovered)==50 and recovered.hist_ok_h1.all() and (~recovered.hist_ok_h5).all()
cols=['Y_cs_bps_actual','Y_cs_bps_L0','Y_cs_bps_B1s_own','Y_cs_bps_B1s'];parts=[];oldparts=[]
for m in pd.period_range('2021-01','2023-12',freq='M').astype(str):
    for g in GROUPS:
        p=ROOT/('wf_v8_spot_dom' if g=='spot_dominant' else 'wf_v8_perp_dom')/'tasks'/f'{m}_h5_main_preds.parquet'
        old=read(p,['event_id','day']+cols);old['group']=g;oldparts.append(old)
        missing=recovered[recovered.month.eq(m)&recovered.group.eq(g)]
        q=pd.concat([old,missing[old.columns]],ignore_index=True)
        # Preserve the frozen serialization before residuals and squaring.
        q[cols]=q[cols].astype('float32');assert np.array_equal(q.iloc[:len(old)][cols].to_numpy(),old[cols].to_numpy())
        parts.append(q)
full=pd.concat(parts,ignore_index=True);legacy=pd.concat(oldparts,ignore_index=True)
ref=pd.read_csv(BASE/'results/2026-12-05_rerun23_lead_stability/tables/A_period_r2.csv')
ref=ref[(ref.feature_set=='legacy')&(ref.version=='B')&(ref.horizon==5)&(ref.target_scale=='bps')&(ref.period_scheme=='paper5')]
rows=[];comparison=[]
for sample in ['P1','P2','P3a']:
    lo,hi=PERIODS[sample]
    for g in GROUPS:
        values={}
        for label,df in [('complete',full),('legacy',legacy)]:
            q=df[df.day.ge(lo)&df.day.lt(hi)&df.group.eq(g)];y=q.Y_cs_bps_actual.to_numpy();_,di=np.unique(q.day,return_inverse=True)
            s={k:float(np.bincount(di,weights=np.square(y-q['Y_cs_bps_'+k].to_numpy())).sum()) for k in ['L0','B1s_own','B1s']}
            values[label]=dict(n=len(q),sse_L0=s['L0'],sse_own=s['B1s_own'],sse_both=s['B1s'],own_extra_r2_pp=100*(s['L0']-s['B1s_own'])/s['L0'],cross_increment_r2_pp=100*(s['B1s_own']-s['B1s'])/s['L0'],both_extra_r2_pp=100*(s['L0']-s['B1s'])/s['L0'])
        row=dict(sample=sample,group=g,**values['complete']);row['n_recovered']=values['complete']['n']-values['legacy']['n'];rows.append(row)
        r=ref[(ref.period==ALIASES[sample])&(ref.subset==g)].iloc[0];err=values['legacy']['cross_increment_r2_pp']-r.inc_spot
        comparison.append(dict(sample=sample,group=g,tree_n=values['complete']['n'],legacy_n=values['legacy']['n'],reference_n=r.n,n_recovered=row['n_recovered'],legacy_cross_increment_r2_pp=values['legacy']['cross_increment_r2_pp'],reference_increment_r2_pp=r.inc_spot,legacy_diff=err,reference_passed=abs(err)<=1e-9 and values['legacy']['n']==r.n,same_event_cross_increment_r2_pp=values['complete']['cross_increment_r2_pp'],sample_extension_difference=values['complete']['cross_increment_r2_pp']-values['legacy']['cross_increment_r2_pp']))
E=pd.DataFrame(rows);er=pd.DataFrame(comparison);save(E,'E_ols_corrected.csv');save(er,'E_reconciliation_corrected.csv');assert er.reference_passed.all(),er.to_string()
market=table('AB_period_market_ic.csv');roles=table('C_period_role_ic.csv');monthly=table('A_monthly_market_ic.csv');decomp=table('C_decomposition_independent.csv');original=table('C_decomposition.csv')
joined=decomp.merge(original,on=['sample','leg','statistic'],suffixes=('_new','_old'),validate='one_to_one');assert _parity.matches(joined.value_old.to_numpy(),joined.value_new.to_numpy())
save(joined[['sample','leg','statistic','value_new','value_old']].assign(diff=joined.value_new-joined.value_old,passed=pd.Series(_parity.close(joined.value_old.to_numpy(),joined.value_new.to_numpy()),index=joined.index)),'C_point_estimate_check.csv')
recon=table('reconciliation.csv');counts=table('count_checks.csv');eventaudit=table('E_complete_event_audit.csv')
assert recon.passed.all() and counts.passed.all() and eventaudit.event_set_equal.all() and eventaudit.saved_predictions_bitwise_unchanged.all()
for _,r in E.iterrows():assert r.n==market[(market['sample']==r['sample'])&(market.group==r.group)&market.leg.eq('spot')].n.iloc[0]
oo=pd.read_csv(BASE/'results/2026-12-06_oos2026_run/tables/pooled_metrics.csv')
oo=oo[(oo.protocol=='A')&(oo.month=='ALL')&(oo.horizon==5)&(oo.scale=='bps')&(oo.model=='T23')&oo.role.isin(['leading','following'])]
z=roles[roles['sample'].eq('2026')].merge(oo,left_on=['group','leg'],right_on=['driver','role'],suffixes=('_new','_old'),validate='one_to_one')
assert len(z)==6;z['diff']=z.ic_new-z.ic_old;z['passed']=z['diff'].abs().le(1e-9)&z.n_new.eq(z.n_old);save(z[['group','leg','n_new','n_old','ic_new','ic_old','diff','passed']],'reconciliation_2026.csv');assert z.passed.all()
base=pd.read_csv(BASE/'results/2026-12-06_ic2124/tables/ic_2124.csv');base=base[(base.model=='T23')&(base.scale=='bps')&base['sample'].eq('2021-2024')]
z=roles[roles['sample'].eq('2021-2024')&roles.group.eq('combined')].merge(base,left_on='leg',right_on='role',suffixes=('_new','_old'),validate='one_to_one');z['diff']=z.ic_new-z.ic_old;z['passed']=z['diff'].abs().le(1e-9)&z.n_new.eq(z.n_old);save(z[['leg','n_new','n_old','ic_new','ic_old','diff','passed']],'reconciliation_2124.csv');assert len(z)==2 and z.passed.all()
hourly=table('F_hourly_ic_composition.csv');hourcheck=[]
for sample,q in hourly.groupby('sample'):
    q=q[q.group.eq('combined')];hourcheck.append(dict(sample=sample,total_n=int(q.period_n.iloc[0]),sum_n=int(q.n.sum()),passed=q.n.sum()==q.period_n.iloc[0]))
save(pd.DataFrame(hourcheck),'F_hour_count_checks.csv');assert all(r['passed'] for r in hourcheck)
summ=dict(final_job_id=os.environ['SLURM_JOB_ID'],n_events=int(table('event_counts.csv').n.sum()),period_reconciliation_passed=len(recon),period_max_abs_ic_diff=float(recon.ic_diff.abs().max()),monthly_pilot_passed=2,pilot_max_abs_ic_diff=float(table('pilot_reconciliation.csv').ic_diff.abs().max()),count_checks_passed=len(counts),count_max_abs_diff=int(counts['diff'].abs().max()),oos2026_checks_passed=6,baseline2124_checks_passed=2,E_reference_checks_passed=6,E_reference_max_abs_diff=float(er.legacy_diff.abs().max()),E_recovered_events=len(recovered),E_bitwise_reconstruction_checks=len(checks),E_max_abs_reconstruction_diff=float(checks.max_abs_reconstruction_diff.max()),E_full_event_set_checks=len(eventaudit),C_unchanged_point_checks=len(joined),missing_E_cells=0)
with (OUT/'acceptance.json').open('x') as f:json.dump(summ,f,indent=2)
