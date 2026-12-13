"""Historical-stage adapter; invoke inside one allocated Slurm task.

Task JSON accepts stage H4/H8/H9/C, months (validation months), and smoke.
No scheduler submission or historical-cache fallback is performed here.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

PACKAGE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PACKAGE))
import config

MONTHS = [f'{y}-{m:02d}' for y in range(2020, 2026) for m in range(1, 13)]
HORIZONS = [1, 5, 10, 30, 60]


def command(path, *args, **overrides):
    env = os.environ.copy()
    for key in ['WF_OUT', 'WF_DRIVER', 'WF_LAYERS', 'WF_HORIZONS', 'WF_PARITY', 'V9_MODE', 'V9_OLD_K5']:
        env.pop(key, None)
    env.update({k: str(v) for k, v in overrides.items()})
    argv = [config.PYTHON, str(PACKAGE / 'code' / path), *map(str, args)]
    log = Path(config.WORK_DIR) / 'logs' / 'historical'
    log.mkdir(parents=True, exist_ok=True)
    name = '-'.join([Path(path).stem, *map(str, args), *[f'{k}-{v}' for k, v in overrides.items()]])
    name = name.replace('/', '_')[:180]
    subprocess.run(['/usr/bin/time', '-v', '-o', str(log / (name + '.time')), *argv], env=env, check=True)


def run(stage, months, smoke=False):
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('Numerical stages require an allocated Slurm job')
    if not months or any(m not in MONTHS[12:] for m in months) or len(set(months)) != len(months):
        raise ValueError('Specify unique validation months in 2021-01 through 2025-12')
    if not smoke and months != MONTHS[12:]:
        raise ValueError('A partial calendar must be labeled smoke')
    root = Path(config.DATA_DIR) / 'derived/signal_dataset_v1'
    root.mkdir(parents=True, exist_ok=True)
    for directory in ['2026-12-02_regime_variation/parts', '2026-12-02_regime_variation/tables',
                      '2026-12-02_monthly_consistency/parts', '2026-12-02_monthly_consistency/tables',
                      '2026-12-02_ic_metrics/parts', '2026-12-02_ic_metrics/tables',
                      '2026-12-03_convergence_monthly/tables', '2026-12-03_regime_events/tables',
                      '2026-12-02_driver_asymmetry/parts', '2026-12-02_driver_asymmetry/tables',
                      '2026-12-02_driver_asymmetry/qc']:
        (Path(config.RESULTS_DIR) / directory).mkdir(parents=True, exist_ok=True)
    required = sorted({m for month in months for m in MONTHS[MONTHS.index(month)-12:MONTHS.index(month)+1]})
    for m in required:
        for path in [root / ('lockbox_2025' if m.startswith('2025') else 'dev') / (m + '.parquet'),
                     root / 'lags_v4/K5' / (m + '.parquet')]:
            if not path.is_file():
                raise FileNotFoundError(f'Missing data stage prerequisite: {path}')
    os.environ.update(WF_MONTHS=','.join(months), FIN516_HIST_MONTHS=','.join(required), FIN516_SMOKE=str(int(smoke)))
    if stage == 'H4':
        for m in months:
            k = MONTHS.index(m) - 12
            command('02_events/missing_v4/signal_wf_v3_fast.py', k, WF_OUT='wf_v3_fast')
            for variant in ['K5', 'K1']:
                command('02_events/missing_v4/signal_wf_v4.py', k, WF_OUT='wf_v4_' + variant, LAGS_DIR='lags_v4/' + variant)
        for h in HORIZONS:
            for rule in ['main', 'strict']:
                command('02_events/missing_v4/aggregate_v3.py', 'part', rule, h, WF_DIRS='wf_v3_fast', WF_SUMMARY='wf_v3_all')
        command('02_events/missing_v4/aggregate_v3.py', 'merge', WF_DIRS='wf_v3_fast', WF_SUMMARY='wf_v3_all')
        for variant in ['K5', 'K1']:
            for h in HORIZONS:
                command('02_events/missing_v4/aggregate_v4.py', 'part', 'main', h, WF_DIRS='wf_v4_' + variant, WF_SUMMARY='wf_v4_' + variant)
            command('02_events/missing_v4/aggregate_v4.py', 'merge', WF_DIRS='wf_v4_' + variant, WF_SUMMARY='wf_v4_' + variant)
        for h in HORIZONS:
            command('02_events/missing_v4/make_tables.py', h)
        command('02_events/missing_v4/make_tables.py', 'merge')
    elif stage == 'H8':
        for m in months:
            for driver in ['perp', 'spot']:
                command('driver_v8/refit.py', MONTHS.index(m)-12, WF_OUT=f'wf_v8_{driver}_dom', WF_DRIVER=driver+'_dominant', LAGS_DIR='lags_v4/K5', WF_LAYERS='L0,B1s_own,B1s')
                command('driver_v8/refit.py', MONTHS.index(m)-12, WF_OUT=f'wf_v8_{driver}_dom_full', WF_DRIVER=driver+'_dominant', LAGS_DIR='lags_v4/K5')
    elif stage == 'H9':
        for m in months:
            command('regime_v9/signal_wf_v9.py', MONTHS.index(m)-12, V9_MODE='roll', LAGS_DIR='lags_v4/K5')
            if not smoke:
                command('regime_v9/signal_wf_v9.py', MONTHS.index(m)-12, V9_MODE='exp', LAGS_DIR='lags_v4/K5')
        if not smoke:
            for k in range(9):
                command('regime_v9/signal_wf_v9.py', k, V9_MODE='loo', LAGS_DIR='lags_v4/K5')
    elif stage == 'C':
        for m in months:
            k = MONTHS.index(m)-12
            command('ic_v11/compute.py', 'month', k)
            command('monthly_v10/month.py', k)
            command('03_features_models/collinearity_v6/signal_wf_v6.py', k, WF_OUT='wf_v6_collin_K5', LAGS_DIR='lags_v4/K5')
        for h in [5, 60]:
            command('03_features_models/collinearity_v6/aggregate_v6.py', 'part', h, WF_OUT='wf_v6_collin_K5')
        command('03_features_models/collinearity_v6/aggregate_v6.py', 'merge', WF_OUT='wf_v6_collin_K5')
        for m in (required if smoke else MONTHS):
            command('02_events/convergence_v12/compute.py', 'month', MONTHS.index(m))
        if smoke:
            return
        command('regime_v9/composition.py', 'prepare')
        for i in range(3):
            command('regime_v9/analyze_metrics.py', i)
            command('regime_v9/composition.py', i)
        command('regime_v9/merge.py')
        for i in range(36):
            command('ic_v11/compute.py', 'period', i)
        command('ic_v11/finalize.py')
        for i in range(72):
            command('monthly_v10/stats.py', i)
        command('monthly_v10/merge.py')
        for i in range(45):
            command('02_events/convergence_v12/compute.py', 'period', i)
        command('02_events/convergence_v12/finalize.py')
        command('02_events/convergence_v12/sample_ids.py')
        command('02_events/convergence_v12/bridge.py')
        events = Path(config.RESULTS_DIR) / '2026-12-03_regime_events'
        inputs = PACKAGE / 'code/02_events/events_v12/inputs'
        shutil.copyfile(inputs / 'events.csv', events / 'events.csv')
        shutil.copyfile(inputs / 'expected_signs.csv', events / 'tables/expected_signs.csv')
        for name in ['monthly_extra', 'analyze', 'analysis2', 'daily_share']:
            command(f'02_events/events_v12/{name}.py')
    else:
        raise ValueError(stage)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=['H4', 'H8', 'H9', 'C'])
    parser.add_argument('--months', default=','.join(MONTHS[12:]))
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    task = json.loads(os.environ.get('FIN516_TASK_JSON', '{}'))
    run(args.stage or task['stage'], task.get('months', args.months.split(',')), task.get('smoke', args.smoke))
