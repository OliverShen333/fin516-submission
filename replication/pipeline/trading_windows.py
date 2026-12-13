"""Delay and gross return tasks, preserving the original per-script thread profiles."""
import importlib
import json
import os
from pathlib import Path
import sys

DATA = 'data:derived/signal_dataset_v1/wf_v24_delay23/'
DELAY = 'results/2026-12-05_delay23/'
GROSS = 'results/2026-12-04_gross_vs_cost/'
GRID = 'results/2026-12-05_net_returns_grid/'
BASE = '04_trading/delay23/'
LEGACY = BASE+'legacy_gross/'


def records(development, smoke):
    plan = []

    def group(phase, indices, dependencies, outputs):
        ids = []
        for index in indices:
            name = f'{phase}-{index}'
            ids.append(name)
            plan.append(dict(id=name, depends=dependencies, commands=[['pipeline/trading_windows.py']],
                             payload=dict(phase=phase, index=index, smoke=smoke), outputs=outputs(index)))
        return ids

    months = development[12:]

    def cache(i):
        m = development[i]
        return [DATA+p for p in (f'cache/{m}.parquet', f'checks/build_{m}.json', f'checks/inputs_build_{m}.json')]

    def fit(i):
        m = months[i]
        return [DATA+p for p in (f'monthly/{m}.parquet', f'checks/{m}_trials.csv',
                                 f'checks/{m}_fit.json', f'timing/{m}.json')]

    def gross(i):
        m = months[i]
        return [f'data:derived/gross_cost_v19/monthly/{m}.parquet',
                GROSS+f'checks/{m}.json', GROSS+f'checks/{m}_examples.csv']

    def part(i):
        tag = f"h{[1, 5][i//10]}_{['M0', 'M6'][i//5%2]}_{['target', 'L0', 'L1', 'L2', 'L5'][i%5]}"
        return [GROSS+f'tables/parts/{tag}_{s}.csv' for s in ('summary', 'cost')] + [GROSS+f'checks/{tag}_aggregate.json']

    def delay(i):
        tag = f"h{[1, 5][i//6]}_{['O23', 'T23'][i//3%2]}_L{i%3}"
        return ([DELAY+f'tables/parts/{tag}_{s}.csv' for s in ('summary', 'cost', 'paired')] +
                [DATA+f'daily/{tag}_{s}.npz' for s in ('delay', 'x0')])

    builds = group('build', range(len(development)), [], cache)
    fits = group('fit', range(len(months)), builds, fit)
    if smoke:
        group('merge', [0], fits, lambda _: [DELAY+'tables/cost_scenarios.csv', GRID+'checks/pilot'])
    else:
        monthly = group('gross', range(len(months)), [], gross)
        gross_parts = group('part', range(20), monthly, part)
        delay_parts = group('delay', range(12), fits, delay)
        group('merge', [0], gross_parts+delay_parts, lambda _: [
            GROSS+'tables', DELAY+'tables', 'results/2026-12-05_delay23_monthly/tables', GRID+'tables'])
        plan[-1]['capture_changes'] = True
    return plan


def run(phase, index, smoke):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    owner = importlib.import_module('replication.code.04_trading.run_stage')
    config, call = owner.config, owner.call
    data = config.DATA_DIR/'derived/signal_dataset_v1'
    result = config.RESULTS_DIR
    for folder in ['wf_v21_final23/checks','wf_v24_delay23/cache','wf_v24_delay23/checks','wf_v24_delay23/monthly','wf_v24_delay23/timing','wf_v24_delay23/pilot','wf_v24_delay23/daily']:
        (data/folder).mkdir(parents=True, exist_ok=True)
    for folder in ['2026-12-05_delay23/tables/parts','2026-12-05_delay23/checks','2026-12-05_delay23_monthly/tables','2026-12-05_delay23_monthly/checks']:
        (result/folder).mkdir(parents=True, exist_ok=True)
    if phase in ('build', 'fit'):
        call(BASE+phase+'.py', index)
    elif phase in ('gross', 'part'):
        call(LEGACY+'compute.py', 'month' if phase == 'gross' else 'aggregate', index)
    elif phase == 'delay':
        call(BASE+'aggregate.py', index)
    elif phase != 'merge':
        raise ValueError(phase)
    elif smoke:
        import pandas as pd
        spec = json.loads((owner.PACKAGE/'code/03_features_models/oos2026/frozen_spec.json').read_text())
        rates = spec['rules']['fee_round_trip_bps']
        path = result/'2026-12-05_delay23/tables/cost_scenarios.csv'
        if path.exists():
            if pd.read_csv(path).set_index('scenario').cost_bp.to_dict() != rates:
                raise ValueError('Fee protocol mismatch in smoke root')
        else:
            pd.DataFrame([dict(scenario=k, cost_bp=v) for k, v in rates.items()]).to_csv(path,index=False)
        call('04_trading/net_grid/compute.py', '--pilot')
    else:
        call(LEGACY+'merge.py')
        call(BASE+'merge.py')
        call('04_trading/delay23_monthly/compute.py')
        call('04_trading/delay23_monthly/unconditional.py')
        call('04_trading/net_grid/compute.py')


if __name__ == '__main__':
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('Trading fits require Slurm')
    run(**json.loads(os.environ['FIN516_TASK_JSON']))
