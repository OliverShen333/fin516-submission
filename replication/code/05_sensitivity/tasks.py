"""Explicit task lists for REF1 and final23 diagnostics.

The integration launcher owns scheduler submission, dependency receipts, and
resource selection. This module executes one declared task synchronously and
never submits jobs or emits a production receipt.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

PACKAGE = Path(__file__).resolve().parents[2]


def tasks(stage):
    result = []
    previous = []

    def phase(name, script, arguments, outputs):
        nonlocal previous
        current = []
        for index, argv in enumerate(arguments):
            task_id = f'{stage}.{name}.{index}'
            threads={'Q1':2,'Q2':4,'MD':1}[stage]
            result.append(dict(id=task_id, depends_on=previous,
                               argv=[script] + list(map(str, argv)),
                               env={'SLURM_ARRAY_TASK_ID': str(index),
                                    'OPENBLAS_NUM_THREADS':str(threads),
                                    'OMP_NUM_THREADS':str(threads),
                                    'MKL_NUM_THREADS':str(threads),
                                    'NUMEXPR_NUM_THREADS':'1'},
                               resources=dict(cpus=threads,memory_gib=16 if stage in ['Q1','Q2'] else 8),
                               outputs=outputs[index]))
            current.append(task_id)
        previous = current

    if stage == 'Q1':
        code = 'code/05_sensitivity/referee_pkg1/'
        # Original pilot includes two complete production-sized fit windows.
        phase('pilot-fit', code+'fit.py', [['pilot']],
              [['data:derived/wf_v33_referee_pkg1/predictions/2021-01.parquet',
                'data:derived/wf_v33_referee_pkg1/predictions/2025-12.parquet']])
        phase('pilot-evaluation', code+'pilot.py', [[]],
              [['data:derived/wf_v33_referee_pkg1/parts/A_pilot_bootstrap_reconciliation.csv']])
        phase('pilot-trading', code+'economics_c.py', [['--pilot']],
              [['data:derived/wf_v33_referee_pkg1/parts/C_pilot_reconciliation.csv']])
        phase('fit', code+'fit.py', [['full'] for _ in range(8)],
              [[f'data:derived/wf_v33_referee_pkg1/predictions/{2021+k//12}-{k%12+1:02d}.parquet'
                for k in range(lane,60,8) if k not in [0,59]] for lane in range(8)])
        phase('evaluate', code+'evaluate_a.py', [[] for _ in range(8)],
              [[f'data:derived/wf_v33_referee_pkg1/parts/A_{k}.csv'] for k in range(8)])
        phase('formation', code+'formation_b.py', [[]],
              [['data:derived/wf_v33_referee_pkg1/parts/B_formation_decomposition.csv',
                'data:derived/wf_v33_referee_pkg1/parts/B_edge_cases.csv']])
        phase('economics', code+'economics_c.py', [[]],
              [[f'data:derived/wf_v33_referee_pkg1/parts/{x}.csv' for x in ['C1_bridge','C2_breakeven','C3_capacity']]])
        phase('finalize', code+'finalize.py', [[]],
              [[f'results:2026-12-06_referee_pkg1/tables/{x}.csv' for x in ['A_baselines','B_formation_decomposition','B_edge_cases','C1_bridge','C2_breakeven','C3_capacity']]])
    elif stage == 'Q2':
        code='code/05_sensitivity/referee_pkg2/'
        months=[f'2026-{m:02d}' for m in range(1,12)]
        phase('lead',code+'legacy.py',
              [['lead',m,g] for m in months for g in ['perp_dominant','spot_dominant']],
              [[f'data:derived/wf_v34_referee_pkg2/lead/{g}/{m}/tasks/{m}_h{h}_main_preds.parquet' for h in [1,5]]
               for m in months for g in ['perp_dominant','spot_dominant']])
        phase('panel',code+'legacy.py',[['panel',m] for m in months],
              [[f'data:derived/wf_v34_referee_pkg2/panel/all/{m}/tasks/{m}_h{h}_main_preds.parquet' for h in [1,5]] for m in months])
        phase('horizon',code+'legacy.py',[['horizon',m] for m in months],
              [[f'data:derived/wf_v34_referee_pkg2/horizon/all/{m}/tasks/{m}_h{h}_main_preds.parquet' for h in [1,5,10,30,60]] for m in months])
        phase('trees',code+'trees.py',[[m,s,l] for m in months for s in ['norm','bps'] for l in ['cs','cp']],
              [[f'data:derived/wf_v34_referee_pkg2/trees/{m}_{s}_{l}.parquet'] for m in months for s in ['norm','bps'] for l in ['cs','cp']])
        phase('general-cache',code+'general_cache.py',[[m] for m in months],
              [[f'data:derived/wf_v34_referee_pkg2/general_cache/{m}.parquet'] for m in months])
        phase('general-models',code+'general_models.py',[[kind,m] for m in months for kind in ['tree','mlp']],
              [[f'data:derived/wf_v34_referee_pkg2/general_{kind}/preds/{m}.parquet'] for m in months for kind in ['tree','mlp']])
        phase('horizon-final',code+'horizon_final23.py',[[m] for m in months],
              [[f'data:derived/wf_v34_referee_pkg2/horizon_final23/{m}/h{h}_Y_{l}_{s}.parquet'
                for h in [1,5,10,30,60] for l in ['cs','cp'] for s in ['norm','bps']] for m in months])
        phase('lead-reduce',code+'tables.py',[['A']],
              [['results:2026-12-06_referee_pkg2/tables/A_lead_2026.csv']])
        phase('panel-reduce',code+'tables.py',[['B']],
              [['results:2026-12-06_referee_pkg2/tables/B_monthly_2026.csv']])
        phase('tree-reduce',code+'c_tables.py',[[]],
              [['results:2026-12-06_referee_pkg2/tables/C_group_retrain_2026.csv']])
        phase('general-reduce',code+'d_tables.py',[[]],
              [['results:2026-12-06_referee_pkg2/tables/D_general_2026.csv']])
        phase('horizon-reduce',code+'tables.py',[['E']],
              [['results:2026-12-06_referee_pkg2/tables/E_horizon_2026.csv']])
        phase('final-horizon-reduce',code+'horizon_final23.py',[['summary']],
              [['results:2026-12-06_referee_pkg2/tables/E_horizon_final23_disambiguation.csv']])
        # The source explicitly repairs a December training-label endpoint.
        phase('endpoint-repair',code+'repair_e_cache.py',[[]],
              [['data:derived/wf_v34_referee_pkg2/repaired_lags/K5/2025-12.parquet']])
        phase('repaired-refits',code+'e_refit.py',[[m] for m in months],
              [[f'data:derived/wf_v34_referee_pkg2/horizon_repaired/all/{m}/tasks/{m}_h60_main_preds.parquet',
                f'data:derived/wf_v34_referee_pkg2/horizon_final23_repaired/{m}/h60_Y_cs_norm.parquet'] for m in months])
        phase('repair-pilot',code+'e_pilot.py',[[]],
              [['results:2026-12-06_referee_pkg2/tables/E_pilot_repair.csv']])
        phase('repair-reduce',code+'e_finish.py',[[]],
              [['results:2026-12-06_referee_pkg2/tables/E_repair_finish.json']])
        phase('historical',code+'tables.py',[['Ahistorical',h] for h in [1,5]],
              [[f'results:2026-12-06_referee_pkg2/tables/A_B_historical_h{h}.csv'] for h in [1,5]])
        phase('finalize',code+'finalize.py',[[]],
              [['results:2026-12-06_referee_pkg2/tables/acceptance_summary.csv']])
    elif stage == 'MD':
        code = 'code/03_features_models/final23_diag/'
        months = [f'{y}-{m:02d}' for y in range(2021,2026) for m in range(1,13)]
        phase('window',code+'window.py',[[k] for k in range(60)],
              [[f'data:derived/signal_dataset_v1/wf_v22_final23_diag/tasks/{m}_attrib.csv'] for m in months])
        phase('rolling-ci',code+'rolling_ci.py',[[] for _ in range(6)],
              [[f'data:derived/signal_dataset_v1/wf_v22_final23_diag/tasks/{m}_attrib_ci.csv'
                for m in months[k*10:k*10+10]] for k in range(6)])
        phase('oos-attribution',code+'oos20k.py',[[] for _ in range(6)],
              [[f'data:derived/signal_dataset_v1/wf_v22_final23_diag/tasks/{m}_{scale}_oos20k.npz'
                for m in months[k*10:k*10+10] for scale in ['norm','bps']] for k in range(6)])
        phase('predict',code+'predict.py',[[k] for k in range(60)],
              [[f'data:derived/signal_dataset_v1/wf_v22_final23_diag/tasks/retry1_{m}_predictions.parquet'] for m in months])
        phase('evaluate',code+'evaluate.py',[[k] for k in range(66)],
              [[f'data:derived/signal_dataset_v1/wf_v22_final23_diag/tasks/eval_{period}.csv']
               for period in ['ALL','P0','P1','P2a','P2b','P2c']+months])
        phase('period',code+'aggregate.py',[['period',k] for k in range(10)],
              [[f'data:derived/signal_dataset_v1/wf_v22_final23_diag/tasks/period_{period}_{scale}.csv']
               for period in ['P0','P1','P2a','P2b','P2c'] for scale in ['norm','bps']])
        phase('formation',code+'formation.py',[[k] for k in range(6)],
              [[f'data:derived/signal_dataset_v1/wf_v22_final23_diag/tasks/formation_{2020+k}_length.csv'] for k in range(6)])
        phase('fundcoef',code+'fundcoef.py',[[k] for k in range(6)],
              [[f'data:derived/signal_dataset_v1/wf_v22_final23_diag/tasks/fundcoef_{p}.csv'] for p in ['ALL','P0','P1','P2a','P2b','P2c']])
        phase('interactions',code+'interactions.py',[[k] for k in range(4)],
              [[f'data:derived/signal_dataset_v1/wf_v22_final23_diag/tasks/interactions_{t}.csv'] for t in ['Y_cs_norm','Y_cp_norm','Y_cs_bps','Y_cp_bps']])
        phase('merge',code+'aggregate.py',[['merge']],
              [['results:2026-12-05_final23_diag/tables/pooled_oos_attribution.csv']])
        phase('extra',code+'merge_extra.py',[[]],
              [[f'results:2026-12-05_final23_diag/tables/{x}.csv' for x in ['funding_ols_h5','tree_group_retrain','tree_importance']]])
    else:
        raise ValueError('No validated task list for '+stage)
    return result


def initialize():
    for name in ['FIN516_DATA_DIR','FIN516_RESULTS_DIR','FIN516_WORK_DIR']:
        if not os.environ.get(name):
            raise RuntimeError(name+' is required for numerical tasks')
        Path(os.environ[name]).mkdir(parents=True,exist_ok=True)
    data=Path(os.environ['FIN516_DATA_DIR'])
    results=Path(os.environ['FIN516_RESULTS_DIR'])
    for directory in [data/'derived/wf_v33_referee_pkg1',
                      data/'derived/signal_dataset_v1/wf_v22_final23_diag',
                      data/'derived/wf_v34_referee_pkg2']:
        for child in ['predictions','parts','tasks','timing','checks','logs','fits','fit_events']:
            (directory/child).mkdir(parents=True,exist_ok=True)
    for name in ['2026-12-06_referee_pkg1','2026-12-06_referee_pkg2','2026-12-05_final23_diag']:
        for child in ['tables','checks','parts','report']:
            (results/name/child).mkdir(parents=True,exist_ok=True)
    for family in ['general_tree','general_mlp']:
        for child in ['preds','checks','timing','trials','coef','importance','diagnostics','symmetry']:
            (data/'derived/wf_v34_referee_pkg2'/family/child).mkdir(parents=True,exist_ok=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--stage',choices=['Q1','Q2','MD'],required=True)
    parser.add_argument('--task')
    args=parser.parse_args()
    plan=tasks(args.stage)
    if args.task is None:
        print(json.dumps(dict(schema_version=1,stage=args.stage,tasks=plan),indent=2))
        return
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('Numerical tasks require Slurm')
    task=next(t for t in plan if t['id']==args.task)
    if int(os.environ.get('SLURM_CPUS_PER_TASK','1'))<task['resources']['cpus']:
        raise RuntimeError('Task requires at least '+str(task['resources']['cpus'])+' allocated CPUs for its historical thread configuration')
    initialize()
    env=os.environ.copy()
    env.update(task['env'])
    subprocess.run([sys.executable,str(PACKAGE/task['argv'][0])]+task['argv'][1:],
                   env=env,check=True)


if __name__=='__main__':main()
