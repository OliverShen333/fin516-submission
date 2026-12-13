"""Synchronous trading stage tasks for the shared Slurm launcher; never submits jobs."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

PACKAGE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PACKAGE))
import config


def call(relative, *args):
    env=os.environ.copy()
    threads=1 if '/legacy_gross/' in relative else 2 if '/net_grid/' in relative else 4
    env.update({key:str(threads) for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','MLP_THREADS','NUMBA_NUM_THREADS']})
    env['NUMEXPR_NUM_THREADS']='1'
    env['PYTHONNOUSERSITE']='1'
    subprocess.run([sys.executable, str(PACKAGE/'code'/relative), *map(str,args)],check=True,env=env)


def launcher_entry(stages):
    """No-argument registry entry; consume the launcher's task JSON if supplied."""
    task=json.loads(os.environ.get('FIN516_TASK_JSON','{}'))
    extra=[]
    if task.get('smoke') or os.environ.get('FIN516_SMOKE')=='1':extra.append('--smoke')
    months=task.get('months')
    if months:
        extra+=['--months',*(months.split(',') if isinstance(months,str) else months)]
    for stage in stages:
        sys.argv=[sys.argv[0],stage,*extra]
        main()


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('stage',choices=['trading','oos-core','oos-tables','oos-post','descriptive','cumret'])
    p.add_argument('--months',nargs='+')
    p.add_argument('--smoke',action='store_true')
    a=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('Numerical stages require a Slurm allocation')
    data=Path(config.resolve('data','derived/signal_dataset_v1'))
    result=Path(config.resolve('repo','results'))
    # Import-time writers need explicit parents even in an empty run.
    for folder in ['wf_v21_final23/checks','wf_v24_delay23/cache','wf_v24_delay23/checks','wf_v24_delay23/monthly','wf_v24_delay23/timing','wf_v24_delay23/pilot','wf_v24_delay23/daily']:
        (data/folder).mkdir(parents=True,exist_ok=True)
    for folder in ['2026-12-05_delay23/tables/parts','2026-12-05_delay23/checks','2026-12-05_delay23_monthly/tables','2026-12-05_delay23_monthly/checks']:
        (result/folder).mkdir(parents=True,exist_ok=True)
    months=a.months or (['2026-01'] if a.smoke else [f'2026-{m:02d}' for m in range(1,12)])
    out=data/'wf_v30_oos2026';res=result/'2026-12-06_oos2026_run'
    common=['--sample','oos2026','--months',','.join(months),'--output',out,'--result',res,'--mode','rerun']
    if a.stage=='trading':
        development=[f'{y}-{m:02d}' for y in range(2020,2026) for m in range(1,13)]
        for i in range(13 if a.smoke else 72):call('04_trading/delay23/build.py',i)
        for i in range(1 if a.smoke else 60):call('04_trading/delay23/fit.py',i)
        if a.smoke:
            # Fee rates are versioned protocol inputs, not estimated results.
            # Full T's merge produces the enriched scenario table; the bounded
            # smoke needs only the same four scenario/rate definitions.
            import pandas as pd
            spec=json.loads((PACKAGE/'code/03_features_models/oos2026/frozen_spec.json').read_text())
            rates=spec['rules']['fee_round_trip_bps']
            path=result/'2026-12-05_delay23/tables/cost_scenarios.csv'
            if path.exists():
                got=pd.read_csv(path).set_index('scenario').cost_bp.to_dict()
                if got!=rates:raise ValueError('Fee protocol mismatch in smoke root')
            else:
                pd.DataFrame([dict(scenario=k,cost_bp=v) for k,v in rates.items()]).to_csv(path,index=False)
            call('04_trading/net_grid/compute.py','--pilot')
            return
        legacy='04_trading/delay23/legacy_gross/'
        for i in range(60):call(legacy+'compute.py','month',i)
        for i in range(20):call(legacy+'compute.py','aggregate',i)
        call(legacy+'merge.py')
        for i in range(12):call('04_trading/delay23/aggregate.py',i)
        call('04_trading/delay23/merge.py')
        call('04_trading/delay23_monthly/compute.py')
        call('04_trading/delay23_monthly/unconditional.py')
        call('04_trading/net_grid/compute.py')
    elif a.stage=='oos-core':
        from datetime import date
        sys.path.insert(0,str(PACKAGE/'code/03_features_models/oos2026'))
        from safety import previous
        # Historical 2025 caches are rebuilt by T, not reused from external roots.
        prep=sorted(set(months+[m for tm in months for m in previous(tm)]))
        call('05_sensitivity/oos_adapted/build_lags_2026.py',','.join(m for m in prep if m>='2026-01'))
        call('03_features_models/oos2026/prepare.py','--sample','oos2026','--months',','.join(prep),'--output',out,'--result',res,'--mode','rerun')
        call('03_features_models/oos2026/fit.py',*common,'--kind','both')
        call('03_features_models/oos2026/fit.py',*common,'--protocol','B','--kind','both')
        call('03_features_models/oos2026/finalize.py',*common)
    elif a.stage=='oos-tables':
        call('03_features_models/oos2026/evaluate.py',*common)
        call('03_features_models/oos2026/trading.py',*common)
        call('03_features_models/oos2026/finalize.py',*common)
    elif a.stage=='oos-post':
        call('03_features_models/oos2026/references.py')
        for script in ['diagnostics','composition','consistency','finalize']:
            call('03_features_models/oos2026/'+script+'.py',*common)
    elif a.stage=='descriptive':
        desc=result/'2026-12-06_oos2026_desc';work=data/'wf_v31_oos2026_desc'
        args=['--result',desc,'--output',work,'--mode','rerun']
        call('03_features_models/oos2026/descriptive.py',*args,'--sample','pseudo2025','--months',','.join(f'2025-{m:02d}' for m in range(1,13)),'--stage','reference')
        for i in range(len(months)):
            call('03_features_models/oos2026/descriptive.py',*args,'--sample','oos2026','--months',','.join(months),'--stage','fit','--index',i)
        call('03_features_models/oos2026/descriptive.py',*args,'--sample','oos2026','--months',','.join(months),'--stage','summarize')
        call('03_features_models/oos2026/descriptive_report.py')
    elif a.stage=='cumret':
        call('04_trading/cumret/compute.py',*(['--pilot'] if a.smoke else []))


if __name__=='__main__':main()
