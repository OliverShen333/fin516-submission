"""Reduce computed REF1 parts and verify upstream parity."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
from common_ref import *
def main():
    assert_job()
    a=pd.concat([pd.read_csv(WORK/'parts'/f'A_{k}.csv') for k in range(8)],ignore_index=True)
    driver_labels={'spot_dominant':'spot_led','perp_dominant':'perp_led','combined':'combined','balanced':'balanced'}
    a['driver_label']=a.driver.map(driver_labels)
    assert len(a)==6*3*4*2*9 and not a.duplicated(['period','driver','role','scale','model']).any()
    save(a,RES/'tables'/'A_baselines.csv')
    old=pd.read_csv(RES.parent/'2026-12-05_final23_models/tables/period_metrics.csv')
    got=a[(a.driver=='combined')&a.role.isin(['following','leading'])&a.model.isin(['O23','T23'])]
    cols=['n']+[m+s for m in ['ic','rank_ic','r2_centered'] for s in ['','_lo','_hi']]
    cc=got.merge(old[old.horizon==5],left_on=['upstream_period','driver','role','scale','model'],right_on=['period','driver','role','scale','model'],suffixes=('','_reference'),validate='one_to_one')
    ck=[]
    for _,r in cc.iterrows():
        for col in cols:
            err=abs(r[col]-r[col+'_reference'])
            ck.append(dict(period=r.period,driver=r.driver,role=r.role,scale=r.scale,model=r.model,metric=col,value=r[col],reference=r[col+'_reference'],abs_error=err,passed=bool(err<1e-9)))
    checks=pd.DataFrame(ck);save(checks,RES/'tables'/'A_period_reconciliation.csv')
    audits=[]
    for month in MONTHS:
        for r in json.loads((WORK/'checks'/f'fit_{month}.json').read_text()):
            audits.append(dict(month=month,scale=r['scale'],n_new=r['n_prediction'],n_O23=r['n_O23'],event_ids_equal=r['event_ids_equal'],max_O23_prediction_error=max(r['O23_max_errors'].values()),n_train=r['n_train'],outer_purge_s=r['outer_purge_s'],inner_purge_s=r['inner_purge_s'],design_columns=json.dumps(r['design_columns'])))
    ns=pd.DataFrame(audits);save(ns,RES/'tables'/'A_month_sample_reconciliation.csv')
    for name in ['B_formation_decomposition','B_edge_cases','C1_bridge','C2_breakeven','C3_capacity']:
        d=pd.read_csv(WORK/'parts'/f'{name}.csv')
        if 'driver' in d:d['driver_label']=d.driver.map(driver_labels)
        save(d,RES/'tables'/f'{name}.csv')
    for src,name in [('C_grid_reconciliation.csv','C_grid_reconciliation.csv'),('C_pilot_reconciliation.csv','C_pilot_reconciliation.csv'),('A_pilot_bootstrap_reconciliation.csv','A_pilot_bootstrap_reconciliation.csv')]:
        save(pd.read_csv(WORK/'parts'/src),RES/'tables'/name)
    assert checks.passed.all(),checks[~checks.passed]
    assert (ns.n_new==ns.n_O23).all() and ns.event_ids_equal.all() and (ns.max_O23_prediction_error<1e-9).all()
    ccheck=pd.read_csv(RES/'tables/C_grid_reconciliation.csv');assert ccheck.passed.all()
    paths=[]
    for mo in f.DEV_MONTHS:
        paths.extend([f.ROOT/('dev' if mo<'2025' else 'lockbox_2025')/f'{mo}.parquet',f.ROOT/'lags_v4/K5'/f'{mo}.parquet'])
    for mo in MONTHS:
        paths.extend([SRC/'tasks'/f'{mo}_h{h}_trees.parquet' for h in [1,5]])
        paths.append(f.ROOT/'wf_v24_delay23/monthly'/f'{mo}.parquet')
    paths.extend([RES.parent/'2026-12-05_final23_models/tables/period_metrics.csv',RES.parent/'2026-12-05_net_returns_grid/tables/gross_net_grid.csv',RES.parent/'2026-12-05_net_returns_grid/tables/monthly_reconciliation.csv'])
    save(pd.DataFrame([dict(path=str(p),bytes=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns) for p in paths]),RES/'tables/input_manifest.csv')
    inter=json.loads((WORK/'checks/fit_2021-01.json').read_text())[0]
    b=pd.read_csv(RES/'tables/B_formation_decomposition.csv');edge=pd.read_csv(RES/'tables/B_edge_cases.csv')
    c1=pd.read_csv(RES/'tables/C1_bridge.csv');c2=pd.read_csv(RES/'tables/C2_breakeven.csv');c3=pd.read_csv(RES/'tables/C3_capacity.csv')
    bi=b[(b.period=='ALL')&(b.driver=='combined')].set_index('quantity')
    ef=edge[(edge.period=='ALL')&(edge.driver=='combined')].set_index('case')
    aa=a[(a.period=='ALL')&(a.driver=='combined')&(a.role=='following')&(a.scale=='bps')].set_index('model')
    bridge=c1[c1.h==5].set_index('row');ct=c2[(c2.h==5)&(c2.kappa_bp==0)].set_index('theta');cap=c3[c3.h==5].set_index('top_fraction')
    errs=checks.abs_error.max();grerr=ccheck.mean_g_error.abs().max()
    save(dict(A_reconciliation_passed=bool(checks.passed.all()),A_max_error=float(errs),C_reconciliation_passed=bool(ccheck.passed.all()),C_mean_g_max_error=float(grerr),prediction_months=60,no_2026_observations=True,naive_definition='D/2 per physical leg; norm .5',spline_definition='4 knots; 3 df incl existing linear; add 2 nonlinear per variable'),WORK/'checks'/'acceptance.json')
    print('FINALIZED',len(a),len(checks),errs,grerr,flush=True)

if __name__=='__main__':main()
