"""Independent eligibility/count diagnostics, prediction age groups, and four-rule comparison."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
_fin_sys.path.insert(0, str(_fin_package.parent))
from replication.code.driver_v8.atomic import atomic_csv, atomic_parquet
import os, sys, json
from pathlib import Path
sys.path.insert(0, _fin_config.resolve('legacy', 'scripts'))
import numpy as np
import pandas as pd
from signal_io import ROOT, DEV_MONTHS, load_dev
from build_lags_v4 import prices
RESULT = Path(_fin_config.resolve('repo', 'results/2026-12-01_missing_data_rule'))
TABLES = RESULT/'tables'; TABLES.mkdir(parents=True, exist_ok=True)
PART = TABLES/'parts'; PART.mkdir(parents=True, exist_ok=True)
H = [1,5,10,30,60]
END = int(pd.Period(os.environ.get('FIN516_TARGET_END_MONTH', DEV_MONTHS[-1]),freq='M').end_time.value//1_000_000_000)
INPUT_MONTHS = os.environ.get('FIN516_HIST_MONTHS', ','.join(DEV_MONTHS)).split(',')
VALIDATION_MONTHS = os.environ.get('WF_MONTHS', ','.join(DEV_MONTHS[12:])).split(',')
SMOKE = os.environ.get('FIN516_SMOKE') == '1'
assert all(m in DEV_MONTHS for m in INPUT_MONTHS)
assert all(m in DEV_MONTHS[12:] for m in VALIDATION_MONTHS)
TARGETS = ['Y_cs_norm','Y_cp_norm','Y_cs_bps','Y_cp_bps']

def part(h):
    funnel=[]; zeros=[]; collection=[]; example=None
    for m in INPUT_MONTHS:
        e=load_dev(['event_id','start'],[m]); e['month']=m
        old=pd.read_parquet(ROOT/'lags_v3'/f'{m}.parquet',columns=['event_id',f'hist_ok_h{h}',f'fut_ok_h{h}',f'ys_h{h}',f'yp_h{h}'])
        assert np.array_equal(e.event_id,old.event_id)
        beyond=e.start.to_numpy()+h>END
        row=dict(month=m,year=int(m[:4]),horizon=h,all_events=len(e),old_strict=int((old[f'hist_ok_h{h}']&old[f'fut_ok_h{h}']).sum()),old_main=int(old[f'fut_ok_h{h}'].sum()),beyond_sample_end=int(beyond.sum()))
        for K in [5,1]:
            names=['hist_ok', 'tage_s','tage_p','tzero_s','tzero_p']
            cols=['event_id']+[f'{n}_h{h}' for n in names]
            if h!=1:cols+=['hist_ok_h1']
            d=pd.read_parquet(ROOT/'lags_v4'/f'K{K}'/f'{m}.parquet',columns=cols)
            assert np.array_equal(e.event_id,d.event_id)
            assert np.array_equal(beyond,d[f'tage_s_h{h}'].to_numpy()==32767), 'calendar endpoint boundary agrees with lag builder'
            eligible=(d[f'hist_ok_h{h}']&d.hist_ok_h1).to_numpy()&~beyond
            row[f'K{K}']=int(eligible.sum()); e[f'K{K}']=eligible
            for leg in 'sp':
                zeros.append(dict(variant=f'K{K}',horizon=h,year=int(m[:4]),leg=leg,n=int(eligible.sum()),zero_n=int(d.loc[eligible,f'tzero_{leg}_h{h}'].sum()),measure='tzero_no_new_trade'))
        assert (e.K1<=e.K5).all()
        for leg in 'sp':
            eligible=old[f'fut_ok_h{h}'].to_numpy()
            zeros.append(dict(variant='old_main',horizon=h,year=int(m[:4]),leg=leg,n=int(eligible.sum()),zero_n=int((old.loc[eligible,f'y{leg}_h{h}']==0).sum()),measure='exact_zero_return'))
        funnel.append(row);collection.append(e)
        if h==60 and example is None and not SMOKE:
            example=find_example(m)
    F=pd.DataFrame(funnel).groupby(['horizon','year'],as_index=False).sum(numeric_only=True)
    atomic_csv(F, PART/f'funnel_h{h}.csv',index=False)
    Z=pd.DataFrame(zeros).groupby(['variant','horizon','year','leg','measure'],as_index=False)[['n','zero_n']].sum();Z['zero_share']=Z.zero_n/Z.n
    atomic_csv(Z, PART/f'zero_h{h}.csv',index=False)
    E=pd.concat(collection,ignore_index=True); checks=[];age_rows=[]
    for K in [5,1]:
        directory=ROOT/f'wf_v4_K{K}'/'tasks'
        for tm in VALIDATION_MONTHS:
            k=DEV_MONTHS.index(tm)-12
            tr=DEV_MONTHS[k:k+12];is_tr=E.month.isin(tr);train_end=E.loc[is_tr,'start'].max()
            ntr=int((is_tr&E[f'K{K}']&(E.start<=train_end-3600)).sum())
            nte=int(((E.month==tm)&E[f'K{K}']).sum())
            M=pd.read_csv(directory/f'{tm}_h{h}_metrics.csv');M=M[(M.layer=='L0')&(M.target=='Y_cs_norm')]
            assert len(M)==1 and M.n_train.iloc[0]==ntr and M.n_test.iloc[0]==nte, (K,h,tm,ntr,nte,M.to_dict())
            checks.append(dict(variant=f'K{K}',horizon=h,test_month=tm,expected_n_train=ntr,actual_n_train=int(M.n_train.iloc[0]),expected_n_test=nte,actual_n_test=int(M.n_test.iloc[0]),passed=True))
        P=pd.concat([pd.read_parquet(directory/f'{tm}_h{h}_main_preds.parquet') for tm in VALIDATION_MONTHS],ignore_index=True)
        assert len(P)==sum(x['actual_n_test'] for x in checks if x['variant']==f'K{K}')
        for t in TARGETS:
            leg='s' if '_cs_' in t else 'p';age=P[f'tage_{leg}'];zero=P[f'tzero_{leg}']
            groups={'tage_0':age==0,'tage_1_to_5':(age.between(1,5))&~zero,'tage_gt5_before_t':(age>5)&~zero,'tzero':zero}
            assert np.column_stack(list(groups.values())).sum(1).min()==1
            assert np.column_stack(list(groups.values())).sum(1).max()==1
            assert sum(int(s.sum()) for s in groups.values())==len(P), 'four age groups sum to qualified validation events'
            for group,sel in groups.items():
                y=P.loc[sel,f'{t}_actual'].to_numpy(float);baseline=P.loc[sel,f'{t}_L0'].to_numpy(float);sst=np.sum((y-baseline)**2)
                for layer in ['FULL1s','B1s']:
                    pred=P.loc[sel,f'{t}_{layer}'].to_numpy(float)
                    age_rows.append(dict(variant=f'K{K}',horizon=h,target=t,leg=leg,layer=layer,target_age_group=group,group_priority='tzero > tage_0 > tage_1_to_5_non_tzero > tage_gt5_non_tzero',n=len(y),sse=np.sum((y-pred)**2),sst=sst,pooled_oos_r2=1-np.sum((y-pred)**2)/sst if sst else np.nan))
    atomic_csv(pd.DataFrame(checks), PART/f'reconciliation_h{h}.csv',index=False)
    atomic_csv(pd.DataFrame(age_rows), PART/f'age_h{h}.csv',index=False)
    if h==60 and not SMOKE:
        assert example is not None, 'real example unavailable'
        (TABLES/'example_h60.json').write_text(json.dumps(example,ensure_ascii=False,indent=2))

def find_example(m):
    k=DEV_MONTHS.index(m)
    lag=pd.read_parquet(ROOT/'lags_v4'/'K5'/f'{m}.parquet')
    pick=lag[(lag.hist_ok_h60)&lag.hist_ok_h1&(lag.tage_s_h60>0)&(lag.tage_s_h60<32767)&(lag.age_max_s_h60>=2)]
    if pick.empty:return None
    e=load_dev(['event_id','start'],[m]);d=prices(k)
    clock=d.clock.to_numpy();v=d[['spot','perp']].to_numpy();best=None
    for r in pick.itertuples():
        t=int(e.loc[e.event_id==r.event_id,'start'].iloc[0]);ix=int(np.searchsorted(clock,t));points=[];ages=[]
        for rel in [-300,-240,-180,-120,-60,0,60]:
            i=ix+rel;legs={}
            for j,leg in enumerate(['spot','perp']):
                z=i
                while z>=0 and not np.isfinite(v[z,j]):z-=1
                assert z>=0
                legs[leg]=dict(has_vwap=bool(np.isfinite(v[i,j])),used_relative_second=int(z-ix),age=int(i-z),filled_price_usdt=float(v[z,j]))
            points.append(dict(relative_second=rel,**legs));ages.append(legs['spot']['age'])
        if not any(2<=a<=5 for a in ages[:5]):continue
        old=pd.read_parquet(ROOT/'lags_v3'/f'{m}.parquet',columns=['event_id','hist_ok_h60','fut_ok_h60']);o=old.loc[old.event_id==r.event_id].iloc[0]
        k1=pd.read_parquet(ROOT/'lags_v4'/'K1'/f'{m}.parquet',columns=['event_id','hist_ok_h60','hist_ok_h1']);one=k1.loc[k1.event_id==r.event_id].iloc[0]
        best=dict(event_id=str(r.event_id),month=m,start=t,horizon=60,exact_age_2=2 in ages[:5],endpoints=points,spot_lag_returns_bp=[float(getattr(r,f's{n}_h60')) for n in range(1,6)],perp_lag_returns_bp=[float(getattr(r,f'p{n}_h60')) for n in range(1,6)],spot_target_bp=float(r.ys_h60),perp_target_bp=float(r.yp_h60),decisions=dict(old_strict=dict(keep=bool(o.hist_ok_h60 and o.fut_ok_h60),reason='The old rule requires contemporaneous VWAPs in both markets at all seven endpoints'),K5=dict(keep=True,reason='Historical endpoint ages for h60 and h1 are at most five seconds; target fallback is retained'),K1=dict(keep=bool(one.hist_ok_h60 and one.hist_ok_h1),reason='A spot historical endpoint is at least two seconds old and exceeds the one-second cap')))
        if best['exact_age_2']:break
    return best

def conclusions():
    rows=[]
    for variant,rule,path in [('old_main','main',ROOT/'wf_v3_all'/'summary'),('old_strict','strict',ROOT/'wf_v3_all'/'summary'),('K5','main',ROOT/'wf_v4_K5'/'summary'),('K1','main',ROOT/'wf_v4_K1'/'summary')]:
        P=pd.read_csv(path/'pooled_r2.csv');M=pd.read_csv(path/'monthly_metrics.csv');Q=pd.read_csv(path/'quintiles.csv');I=pd.read_csv(path/'increments.csv')
        P=P[P.rule==rule];M=M[M.rule==rule];Q=Q[Q.rule==rule];I=I[I.rule==rule]
        def alias(layer,h):
            return {'FULL1s':'B_DEV_FORM_STATE_FUND','B1s':'B','B1s_own':'B_own','B1s_DEV':'B_DEV','B1s_DEV_FORM':'B_DEV_FORM','B1s_DEV_FORM_STATE':'B_DEV_FORM_STATE'}.get(layer,layer) if variant.startswith('old') and h==1 else layer
        def emit(h,t,metric,value,**extra):rows.append(dict(variant=variant,horizon=h,target=t,metric=metric,value=value,**extra))
        for h in H:
            for t in TARGETS:
                def r2(layer):
                    z=P[(P.horizon==h)&(P.target==t)&(P.layer==alias(layer,h))];return z.pooled_oos_r2.iloc[0] if len(z) else np.nan
                z=P[(P.horizon==h)&(P.target==t)&(P.layer==alias('FULL1s',h))]
                emit(h,t,'FULL1s_pooled_oos_r2',r2('FULL1s'),source_layer=alias('FULL1s',h))
                emit(h,t,'FULL1s_months_positive',z.months_positive.iloc[0] if len(z) else np.nan,source_layer=alias('FULL1s',h))
                pairs=[('L0','DEV'),('L0','DRV'),('DEV','DEV_DRV'),('B1s_DEV','B1s_DEV_DRV'),('L0','B1s_own'),('B1s_own','B1s'),('L0','B1s'),('B1s','B1s_DEV'),('B1s','B1s_DRV'),('B1s_DRV','B1s_DEV_DRV'),('B1s_DEV','B1s_DEV_FORM'),('B1s_DEV_DRV','B1s_DEV_FORM'),('B1s_DEV_FORM','B1s_DEV_FORM_STATE'),('B1s_DEV_FORM_STATE','FULL1s'),('FULL1s','FULL1s_AGE')]
                for a,b in pairs:
                    emit(h,t,f'gain_{a}_to_{b}',r2(b)-r2(a),source_layer=f'{alias(a,h)}->{alias(b,h)}')
                    inc=I[(I.horizon==h)&(I.target==t)&(I.base==alias(a,h))&(I.added==alias(b,h))]
                    if len(inc):
                        for stat in ['ci_lo','ci_hi','boot_p_gain_le0']:
                            emit(h,t,f'gain_{a}_to_{b}_{stat}',inc.iloc[0][stat],source_layer=f'{alias(a,h)}->{alias(b,h)}')
                if h==5:
                    for label,a,b in [('2021-01_to_2022-06','2021-01','2022-06'),('2022-07_to_2023-03','2022-07','2023-03'),('2023-04_to_2023-12','2023-04','2023-12'),('2024','2024-01','2024-12'),('2025','2025-01','2025-12')]:
                        mm=M[(M.horizon==h)&(M.target==t)&(M.layer=='FULL1s')&M.test_month.between(a,b)]
                        emit(h,t,f'period_monthly_r2_{label}',mm.oos_r2.mean())
                    q=Q[(Q.horizon==h)&(Q.target==t)&(Q.layer=='FULL1s')].sort_values('q')
                    emit(h,t,'quintile_actual_monotonic_increasing',float((np.diff(q.mean_actual)>=0).all()) if len(q)==5 else np.nan)
            for suffix in ['norm','bps']:
                gains={}
                for leg in ['cs','cp']:
                    t=f'Y_{leg}_{suffix}'
                    z=P[(P.horizon==h)&(P.target==t)].set_index('layer')
                    gains[leg]=z.loc[alias('B1s',h),'pooled_oos_r2']-z.loc[alias('B1s_own',h),'pooled_oos_r2']
                emit(h,f'Y_cs_vs_cp_{suffix}','cross_leg_gain_ratio_cs_over_cp',gains['cs']/gains['cp'] if gains['cp'] else np.nan)
    R=pd.DataFrame(rows)
    atomic_csv(R, TABLES/'conclusions_compare_long.csv',index=False)
    atomic_csv(R.pivot(index=['horizon','target','metric'],columns='variant',values='value').reset_index(), TABLES/'conclusions_compare.csv',index=False)

def merge():
    for tag,name in [('funnel','sample_funnel'),('zero','zero_return_share'),('age','r2_by_target_age'),('reconciliation','sample_reconciliation')]:
        atomic_csv(pd.concat([pd.read_csv(PART/f'{tag}_h{h}.csv') for h in H],ignore_index=True), TABLES/f'{name}.csv',index=False)
    F=pd.read_csv(TABLES/'sample_funnel.csv');R=pd.read_csv(TABLES/'sample_reconciliation.csv')
    for K in [5,1]:
        a=R[R.variant==f'K{K}'].assign(year=lambda d:d.test_month.str[:4].astype(int)).groupby(['horizon','year']).actual_n_test.sum()
        b=F[F.year>=2021].set_index(['horizon','year'])[f'K{K}']
        assert a.sort_index().equals(b.sort_index().rename('actual_n_test'))
    conclusions()
    qcs=[json.loads((ROOT/'lags_v4'/'qc'/f'{m}.json').read_text()) for m in INPUT_MONTHS]
    assert all(all(q['checks'].values()) for q in qcs)
    summary=dict(months=INPUT_MONTHS,smoke=SMOKE,all_five_checks_passed=True,random_events_total=sum(q['naive_events'] for q in qcs),events=sum(q['events'] for q in qcs),max_stored_error=max(x['old_strict_stored_max_abs_error'] for q in qcs for x in q['horizons'].values()),months_qc=qcs)
    (RESULT/'qc_lags_v4.json').write_text(json.dumps(summary,indent=2))
    (RESULT/'qc_counts_v4.json').write_text(json.dumps(dict(rows=len(R),all_passed=bool(R.passed.all()),n_test_year_funnel_equal=True),indent=2))

if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='merge':merge()
    else:part(int(sys.argv[1]) if len(sys.argv)>1 else H[int(os.environ['SLURM_ARRAY_TASK_ID'])])
