"""Execute a single historical work item with the original calendar and command environment."""
import json
import os
from pathlib import Path
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from replication.code.driver_v8.pipeline import PACKAGE, MONTHS, HORIZONS, command, config


def run(stage, months, smoke, phase, key):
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
    windows = [key] if phase == 'window' else []
    if windows and not set(windows).issubset(months):
        raise ValueError(key)
    if stage == 'H4':
        for m in windows:
            k = MONTHS.index(m) - 12
            command('02_events/missing_v4/signal_wf_v3_fast.py', k, WF_OUT='wf_v3_fast')
            for variant in ['K5', 'K1']:
                command('02_events/missing_v4/signal_wf_v4.py', k, WF_OUT='wf_v4_' + variant, LAGS_DIR='lags_v4/' + variant)
        if phase == 'window':
            return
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
        for m in windows:
            for driver in ['perp', 'spot']:
                command('driver_v8/refit.py', MONTHS.index(m)-12, WF_OUT=f'wf_v8_{driver}_dom', WF_DRIVER=driver+'_dominant', LAGS_DIR='lags_v4/K5', WF_LAYERS='L0,B1s_own,B1s')
                command('driver_v8/refit.py', MONTHS.index(m)-12, WF_OUT=f'wf_v8_{driver}_dom_full', WF_DRIVER=driver+'_dominant', LAGS_DIR='lags_v4/K5')
    elif stage == 'H9':
        for m in windows:
            command('regime_v9/signal_wf_v9.py', MONTHS.index(m)-12, V9_MODE='roll', LAGS_DIR='lags_v4/K5')
            if not smoke:
                command('regime_v9/signal_wf_v9.py', MONTHS.index(m)-12, V9_MODE='exp', LAGS_DIR='lags_v4/K5')
        if not smoke and phase == 'fold':
            for k in range(3*key, 3*key+3):
                command('regime_v9/signal_wf_v9.py', k, V9_MODE='loo', LAGS_DIR='lags_v4/K5')
    elif stage == 'C':
        for m in windows:
            k = MONTHS.index(m)-12
            command('ic_v11/compute.py', 'month', k)
            command('monthly_v10/month.py', k)
            command('03_features_models/collinearity_v6/signal_wf_v6.py', k, WF_OUT='wf_v6_collin_K5', LAGS_DIR='lags_v4/K5')
        if phase == 'window':
            return
        if phase == 'ic':
            for i in key:
                command('ic_v11/compute.py', 'period', i)
            return
        if phase == 'stats':
            for i in key:
                command('monthly_v10/stats.py', i)
            return
        if phase == 'period':
            for i in key:
                command('02_events/convergence_v12/compute.py', 'period', i)
            return
        if phase == 'convergence':
            command('02_events/convergence_v12/compute.py', 'month', MONTHS.index(key))
            return
        for h in [5, 60]:
            command('03_features_models/collinearity_v6/aggregate_v6.py', 'part', h, WF_OUT='wf_v6_collin_K5')
        command('03_features_models/collinearity_v6/aggregate_v6.py', 'merge', WF_OUT='wf_v6_collin_K5')
        if smoke:
            return
        command('regime_v9/composition.py', 'prepare')
        for i in range(3):
            command('regime_v9/analyze_metrics.py', i)
            command('regime_v9/composition.py', i)
        command('regime_v9/merge.py')
        command('ic_v11/finalize.py')
        command('monthly_v10/merge.py')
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
    task = json.loads(os.environ['FIN516_TASK_JSON'])
    run(task['stage'], task['months'], task['smoke'], task['phase'], task['key'])
