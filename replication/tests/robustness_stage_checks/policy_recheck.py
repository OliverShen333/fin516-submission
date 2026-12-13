"""Reclassify retained diagnostic outputs under approved one-ULP policy.

Original strict-check CSVs and unmodified-source outputs are never overwritten.
Coefficient and metric checks retain PLAN tolerances; printed panel inputs use
the original six-decimal monthly-panel formatting.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

PACKAGE=Path(__file__).resolve().parents[2]
DIRECTORY=PACKAGE/'code/05_sensitivity/referee_pkg2'
sys.path.insert(0,str(DIRECTORY))
from prediction_parity import compare_prediction, ordered_float32, POLICY


def main():
    assert os.environ.get('SLURM_JOB_ID')
    parser=argparse.ArgumentParser()
    parser.add_argument('--run-data',type=Path,required=True)
    parser.add_argument('--reference-data',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--frozen-policy',type=Path,required=True)
    parser.add_argument('--policy-commit',required=True)
    args=parser.parse_args()
    frozen=json.loads(args.frozen_policy.read_text())
    if frozen['policy_version']!=3:raise ValueError('Require the pushed paper stage frozen v3 policy before numerical recheck')
    if frozen[POLICY]['absolute_floor']!=1e-9 or frozen[POLICY]['max_float32_ulps']!=1:
        raise ValueError('Frozen prediction bounds differ from the approved v3 implementation')
    args.out.mkdir(parents=True,exist_ok=False)
    start=time.perf_counter();predictions=[];analytics=[];printed=[];ulp_failures=[]
    month='2025-01'
    cases=[('panel','adapter',args.run_data/'derived/wf_v34_referee_pkg2/panel/all'/month/'tasks',[1,5],'wf_v9_K5S_roll'),
           ('horizon','adapter',args.run_data/'derived/wf_v34_referee_pkg2/horizon/all'/month/'tasks',[1,5,10,30,60],'wf_v4_K5'),
           ('panel','unmodified_source',args.run_data/'derived/signal_dataset_v1/wf_v9_original_panel_audit/tasks',[1,5,60],'wf_v9_K5S_roll')]
    for mode,implementation,folder,horizons,reference_folder in cases:
        for h in horizons:
            stem=f'{month}_h{h}'
            reference=args.reference_data/'derived/signal_dataset_v1'/reference_folder/'tasks'
            a=pd.read_parquet(folder/(stem+'_main_preds.parquet'))
            b=pd.read_parquet(reference/(stem+'_main_preds.parquet'))
            assert a.event_id.equals(b.event_id),(mode,h,'event IDs')
            for col in a:
                if not col.startswith('Y_'):continue
                report=compare_prediction(a[col].to_numpy(),b[col].to_numpy())
                if col.endswith('_actual'):
                    report.update(policy='actual_outcomes_exact',passed=bool(np.array_equal(a[col],b[col])),ulp_only_pass=False)
                    report['status']='exact' if report['passed'] else 'FAIL'
                predictions.append(dict(mode=mode,implementation=implementation,horizon=h,column=col,**report))
                if report['over_one_ulp_values']:
                    distances=abs(ordered_float32(a[col].to_numpy())-ordered_float32(b[col].to_numpy()))
                    for i in np.flatnonzero(distances>1):
                        ulp_failures.append(dict(mode=mode,implementation=implementation,horizon=h,column=col,
                              event_id=a.event_id.iloc[i],new=float(a[col].iloc[i]),reference=float(b[col].iloc[i]),
                              abs_error=abs(float(a[col].iloc[i])-float(b[col].iloc[i])),float32_ulp=int(distances[i]),
                              allowed_by_absolute_floor=abs(float(a[col].iloc[i])-float(b[col].iloc[i]))<=1e-9))
            for kind,keys in [('coef',['rule','horizon','target','layer','term']),
                              ('metrics',['rule','horizon','target','layer'])]:
                aa=pd.read_csv(folder/(stem+'_'+kind+'.csv'),float_precision='round_trip')
                bb=pd.read_csv(reference/(stem+'_'+kind+'.csv'),float_precision='round_trip')
                merged=aa.merge(bb,on=keys,validate='one_to_one',suffixes=('_new','_ref'))
                assert len(merged)==len(aa),(mode,h,kind,'unmatched rows')
                for col in aa.select_dtypes(include='number'):
                    if col in keys:continue
                    x=merged[col+'_new'].to_numpy(float);y=merged[col+'_ref'].to_numpy(float)
                    exact=col in ['n_train','n_test']
                    passed=bool(np.array_equal(x,y,equal_nan=True)) if exact else bool(np.isclose(x,y,atol=1e-9,rtol=1e-8,equal_nan=True).all())
                    finite=np.isfinite(x)&np.isfinite(y)
                    analytics.append(dict(mode=mode,implementation=implementation,horizon=h,kind=kind,column=col,
                                          cells=len(x),max_abs_error=float(abs(x[finite]-y[finite]).max(initial=0)),
                                          policy='integer_exact' if exact else 'analytic_atol1e-9_rtol1e-8',passed=passed))
            if mode=='panel' and h==5:
                # Import the actual monthly-panel producer, without executing its CLI.
                spec=importlib.util.spec_from_file_location('w7_panel_tables',DIRECTORY/'tables.py')
                module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
                an=module.panelrow(month,a);bn=module.panelrow(month,b)
                for key in an:
                    if not isinstance(an[key],(float,int,np.number)):continue
                    x=float(an[key]);y=float(bn[key])
                    xprint=f'{x:.6f}';yprint=f'{y:.6f}'
                    printed.append(dict(implementation=implementation,column=key,new=x,reference=y,
                                        printed_new=xprint,printed_reference=yprint,decimals=6,
                                        analytic_pass=bool(np.isclose(x,y,atol=1e-9,rtol=1e-8,equal_nan=True)),
                                        printed_unchanged=xprint==yprint,passed=xprint==yprint and bool(np.isclose(x,y,atol=1e-9,rtol=1e-8,equal_nan=True))))
    pd.DataFrame(predictions).to_csv(args.out/'prediction_policy_checks.csv',index=False)
    pd.DataFrame(analytics).to_csv(args.out/'analytic_checks.csv',index=False)
    pd.DataFrame(printed).to_csv(args.out/'printed_panel_checks.csv',index=False)
    pd.DataFrame(ulp_failures).to_csv(args.out/'over_one_ulp_values.csv',index=False)
    groups=[]
    for (mode,implementation),g in pd.DataFrame(predictions).groupby(['mode','implementation']):
        groups.append(dict(mode=mode,implementation=implementation,columns=len(g),
                           exact_columns=int(g.exact.sum()),ulp_only_columns=int(g.ulp_only_pass.sum()),
                           absolute_floor_columns=int(g.absolute_floor_pass.sum()),
                           absolute_floor_values=int(g.absolute_floor_values.sum()),floor_only_values=int(g.floor_only_values.sum()),
                           absolute_floor_prediction_passes=int(g.absolute_floor_values.sum()),
                           ulp_only_prediction_passes=int(g.ulp_only_values.sum()),
                           legacy_abs_fail_columns=int((~g.legacy_abs1e9_pass).sum()),
                           changed_values=int(g.changed_values.sum()),ulp_only_values=int(g.ulp_only_values.sum()),
                           over_one_ulp_values=int(g.over_one_ulp_values.sum()),
                           max_float32_ulp=int(g.max_float32_ulp.max()),passed=bool(g.passed.all())))
    summary=dict(job=os.environ['SLURM_JOB_ID'],policy=POLICY,frozen_policy_version=frozen['policy_version'],
                 policy_commit=args.policy_commit,frozen_policy_sha256=hashlib.sha256(args.frozen_policy.read_bytes()).hexdigest(),
                 prediction_groups=groups,analytic_checks=len(analytics),analytic_failures=sum(not r['passed'] for r in analytics),
                 printed_checks=len(printed),printed_digit_changes=sum(not r['printed_unchanged'] for r in printed),
                 passed=all(r['passed'] for r in predictions+analytics+printed),seconds=time.perf_counter()-start,
                 scope='retained diagnostic fits; monthly panel printing checked; full manuscript validation remains separate')
    (args.out/'summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2),flush=True)
    assert summary['passed'],'Policy or downstream checks failed; see preserved reports'


if __name__=='__main__':main()
