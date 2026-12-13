"""Recompute the empirical assertions that remain literal in the manuscript.

Thresholds here describe the unchanged printed claims. They are acceptance
conditions, never replacement estimates or inputs to numerical producers.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import pandas as pd

P=Path(__file__).resolve().parents[1]


def check(results,output):
    results=Path(results).resolve()
    inputs={}
    records=[]
    def table(relative):
        path=(results/relative).resolve()
        if not path.is_relative_to(results):raise ValueError('Claim source escapes generated results')
        inputs[relative]=hashlib.sha256(path.read_bytes()).hexdigest()
        return pd.read_csv(path)
    def run(name,function):
        try:
            passed,detail=function()
            records.append(dict(id=name,passed=bool(passed),detail=detail))
        except Exception as exc:
            records.append(dict(id=name,passed=False,reason=str(exc)))
    def turnover():
        d=table('2026-12-06_data_summary/market_comparison_dataset.csv')
        d=d[d.metric.eq('turnover_USDT_total')].set_index('period')
        ratios=(d.perp/d.spot).to_dict()
        ok=round(ratios['P2'])==2 and all(6<=round(ratios[p])<=9 for p in ['P1','P3','2026-Jan-Nov'])
        return ok,dict(perpetual_to_spot=ratios,rounding='nearest whole multiple for approximate prose')
    def funding():
        d=table('2026-12-05_final23_diag/tables/funding_ols_h5.csv')
        d=d[d.period.eq('ALL')&d.h.eq(5)&d.model.eq('OLS')&d['drop'].eq('FUND')&d.subset.eq('ALL')&d.target.isin(['Y_cs_norm','Y_cp_norm','Y_cs_bps','Y_cp_bps'])]
        ic=float(d.delta_ic.abs().max());r2=float(d.delta_r2.abs().max()*100)
        return len(d)==4 and ic<.001 and r2<.01,dict(cells=len(d),max_abs_delta_ic=ic,max_abs_delta_r2_pp=r2)
    def positive_months():
        d=table('2026-12-08_leg_data/tables/monthly_legs_wide.csv')
        d=d[d['sample'].astype(str).eq('2026')&d.model.eq('T23')&d.scale.eq('bps')&d.driver.eq('combined')]
        return len(d)==11 and d.month.nunique()==11 and (d[['spot_leg_ic','perp_leg_ic']]>0).all().all(),dict(months=d.month.tolist(),positive_spot=int(d.spot_leg_ic.gt(0).sum()),positive_perp=int(d.perp_leg_ic.gt(0).sum()))
    def high_thresholds():
        d=table('2026-12-06_oos2026_run/tables/trading_drill.csv')
        d=d[d.scope.eq('pooled')&d.h.eq(5)&d.L.eq(1)&d.model.eq('T23')&d.scenario.eq('gross')]
        # Empty selections are omitted by the native producer; emitted rows have positive n.
        bad=d[d.theta.astype(str).isin(['2','2.0','3','3.0','5','5.0'])&d.n.gt(0)]
        return len(d)>0 and len(bad)==0,dict(positive_count_high_threshold_rows=len(bad),tested_thresholds=[2,3,5])
    def positive_net():
        d=table('2026-12-05_net_returns_grid/tables/gross_net_grid.csv')
        bad=d[d.L.ge(1)&d.n.ge(1000)&d.mean_net.gt(0)]
        o=table('2026-12-06_oos2026_run/tables/trading_drill.csv')
        ob=o[o.L.ge(1)&o.n.ge(1000)&o.scenario.ne('gross')&o['mean'].gt(0)]
        f=table('2026-12-08_ffill_entry/tables/gross_net_grid.csv')
        # The forward-fill table uses the same net-mean naming as its native reducer.
        col='mean_net' if 'mean_net' in f else 'net_mean' if 'net_mean' in f else 'mean'
        eligible=f.L.ge(1)&f.n.ge(1000)&f[col].gt(0)
        if col=='mean':eligible &= f.scenario.ne('gross')
        if 'mode' in f:eligible &= f['mode'].eq('ffill')
        fb=f[eligible]
        return len(bad)+len(ob)+len(fb)==0,dict(development_failures=len(bad),holdout_failures=len(ob),forward_fill_failures=len(fb))
    def zero_share():
        d=table('2026-12-08_zero_share/tables/zero_share.csv')
        d=d[d['sample'].astype(str).isin(['2021-2025','2026'])&d.h.eq(5)&d.event_type.eq('combined')]
        value=float(d.share_zero_nofill.max())
        return len(d)==4 and value<.0004,dict(cells=len(d),max_no_trade_zero_percent=100*value)
    def ticks():
        d=table('2026-12-06_binance_tick/tables/tick_summary.csv')
        values=sorted(set(d.tick_USDT.round(2)))
        return len(d)==14 and values==[.01,.10],dict(market_years=len(d),tick_values_usdt=values)
    def daily_ticks():
        d=table('2026-12-06_binance_tick/tables/tick_daily.csv')
        d=d[d.market.eq('perp')&d.year.eq(2023)]
        return len(d)==7 and round(d.tick_USDT.min(),2)==.03 and round(d.tick_USDT.max(),2)==.10,dict(days=len(d),minimum=float(d.tick_USDT.min()),maximum=float(d.tick_USDT.max()))
    def cutpoints():
        d=table('2026-12-08_scale_diag/tables/cutpoints.csv')
        d=d[d.variable.eq('D')&d.scheme.eq('fixed')].sort_values('quantile')
        values=[f'{v:.2f}' for v in d.cutpoint]
        return values==['0.60','0.97','1.52'],dict(displayed_cutpoints=values)
    def paired_general():
        d=table('2026-12-05_gmlp23/tables/mlp_vs_t1.csv')
        d=d[d.horizon.eq(5)&d.scale.eq('bps')&d.subset.eq('grid5')&d.axis.eq('zc')&d.metric.eq('ic')]
        return len(d)==12 and d['diff'].lt(0).all(),dict(comparisons=len(d),negative_differences=int(d['diff'].lt(0).sum()))
    def labels():
        d=table('2026-12-06_sensitivity/tables/label_composition.csv')
        d=d[d.period.isin(['2021-2025','2026'])]
        main=d[d.threshold.eq('main')][['period','driver','share']]
        q=d[d.threshold.ne('main')].merge(main,on=['period','driver'],suffixes=('','_main'),validate='many_to_one')
        change=float((q.share-q.share_main).abs().max()*100)
        return len(q)>0 and change<2.5,dict(max_share_change_percentage_points=change,interpretation='about two rounds to two percentage points')
    def endpoint_difference():
        b=table('2026-12-08_block_sens/tables/block_leg_metrics.csv')
        b=b[b.statistic.eq('spot_tree_ic')&b['sample'].astype(str).eq('2026')&b.block_days.eq(7)]
        m=table('2026-12-08_leg_data/tables/table2_legs_wide.csv')
        m=m[m['sample'].astype(str).eq('2026')&m.scale.eq('bps')&m.model.eq('T23')&m.driver.eq('combined')]
        if len(b)!=1 or len(m)!=1:return False,dict(block_rows=len(b),main_rows=len(m))
        difference=max(abs(float(b.iloc[0][bc])-float(m.iloc[0][mc])) for bc,mc in [('lo','spot_leg_ic_lo'),('hi','spot_leg_ic_hi')])
        return difference<=.001,dict(max_endpoint_difference=difference)
    def event_definitions():
        d=table('2026-12-08_event_def_sens/tables/event_def_sens_summary.csv')
        variants=set(d.variant)
        ok=variants==set(['base','A','B','C','D','E','F'])
        for variant,z in d.groupby('variant'):
            shares=z[z.statistic.eq('perp_share')].set_index('sample/period').value
            ok &= shares['P2']<shares['P1'] and shares['P2']<shares['P3']
            difference=z[z.statistic.eq('F_minus_L_over_D')]
            ok &= len(difference)>0 and difference.lo.gt(0).all()
            ic=z[z.statistic.isin(['spot_T23_ic','perp_T23_ic'])]
            gains=z[z.statistic.isin(['spot_T23_minus_O23_ic','perp_T23_minus_O23_ic'])]
            ok &= len(ic)==4 and ic.value.gt(0).all() and len(gains)==4 and gains.lo.gt(0).all()
        return ok,dict(variants=sorted(variants),rows=len(d))
    def event_baseline():
        a=table('2026-12-08_event_def_sens/tables/baseline_catalogue_parity.csv')
        b=table('2026-12-08_event_def_sens/tables/baseline_ic_parity.csv')
        return len(a)>0 and len(b)==8 and a.passed.all() and b.passed.all(),dict(catalogue_checks=len(a),ic_checks=len(b))
    checks=dict(turnover=turnover,funding=funding,positive_months=positive_months,
                high_thresholds=high_thresholds,positive_net=positive_net,zero_share=zero_share,
                ticks=ticks,daily_ticks=daily_ticks,cutpoints=cutpoints,paired_general=paired_general,
                labels=labels,endpoint_difference=endpoint_difference,event_definitions=event_definitions,event_baseline=event_baseline)
    for name,function in checks.items():run(name,function)
    audit=json.loads((P/'pipeline/numeric_literal_classification.json').read_text())
    for relative,expected in audit['source_sha256'].items():
        if hashlib.sha256((P/'paper'/relative).read_bytes()).hexdigest()!=expected:
            raise ValueError('Manuscript changed since literal classification: '+relative)
    check_ids={r['id'] for r in records}
    ledger_ids={row['id'] for row in json.loads((P/'ledger_specs.json').read_text())['entries']}
    for entry in audit['entries']:
        if set(entry.get('checks',[]))-check_ids:raise ValueError('Unbound empirical check')
        if set(entry.get('ledger_keys',[]))-ledger_ids:raise ValueError('Unbound manuscript macro')
        if entry['classification']=='empirical_claim' and not (entry['checks'] or entry['ledger_keys']):
            raise ValueError('Empirical claim lacks a recomputed binding')
    report=dict(schema_version=1,checks=records,input_sha256=inputs,
                classification_sha256=hashlib.sha256((P/'pipeline/numeric_literal_classification.json').read_bytes()).hexdigest(),
                manuscript_edits=False,passed=all(r['passed'] for r in records))
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
    temporary=output.with_suffix('.tmp');temporary.write_text(json.dumps(report,indent=2)+'\n');temporary.replace(output)
    if not report['passed']:raise RuntimeError('Numerical manuscript claims failed; inspect '+str(output))
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):raise RuntimeError('Claim recomputation requires Slurm')
    check(args.results,args.output)
