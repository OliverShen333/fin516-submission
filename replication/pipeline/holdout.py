"""Keep the protocol B population together. Protocol A has one rolling fit per month."""
import importlib
import json
import os
from pathlib import Path
import sys

P = Path(__file__).resolve().parents[1]
MODEL = '03_features_models/oos2026/'
ROOT = 'data:derived/signal_dataset_v1/wf_v30_oos2026/'


def records(months):
    if not months:
        raise ValueError('O requires evaluation months')
    items = []

    def add(name, outputs, depends=(), index=None):
        items.append(dict(id=name, commands=[['pipeline/holdout.py']], depends=list(depends),
                          payload=dict(months=months, phase=name, index=index),
                          outputs=outputs, requires_2026=True))

    prep = [f'2025-{i:02d}' for i in range(1, 13)] + months
    add('prepare', [ROOT+'lags', ROOT+'prepared'] +
        [ROOT+f'inputs/{prefix}_{m}.json' for prefix in ('build', 'prices') for m in prep] +
        [ROOT+f'inputs/lag_{prefix}_{m}.json' for prefix in ('events', 'prices') for m in months])
    for index, month in enumerate(months):
        paths = [f'A/monthly/{month}.parquet', f'inputs/{month}.json', f'inputs/{month}_delay.json']
        paths += [f'A/signal/{month}_h{h}.parquet' for h in (1, 5)]
        paths += [f'A/diagnostics/{month}_{suffix}' for suffix in
                  ['trials.csv', 'coef.csv', 'epochs.json', 'training.json'] +
                  [f'h{h}_{scale}_gram.npz' for h in (1, 5) for scale in ('norm', 'bps')]]
        add('A-'+month, [ROOT+p for p in paths], ['prepare'], index)
    add('B', [ROOT+p for p in ('B', 'inputs/fixed.json', 'inputs/fixed_delay.json')], ['prepare'])
    audits = [f'eval_{protocol}_{m}_h{h}' for protocol in ('A', 'B') for m in months for h in (1, 5)]
    audits += ['eval_delay_'+m for m in months] + ['trading_drill']
    add('tables', ['results/2026-12-06_oos2026_run/tables'] +
        [ROOT+'inputs/'+a+'.json' for a in audits], [t['id'] for t in items[1:]])
    return items


def run(months, phase, index):
    sys.path.insert(0, str(P.parent))
    owner = importlib.import_module('replication.code.04_trading.run_stage')
    call, config = owner.call, owner.config
    out = config.DATA_DIR/'derived/signal_dataset_v1/wf_v30_oos2026'
    result = config.RESULTS_DIR/'2026-12-06_oos2026_run'
    # authorize() always emits evaluation_provenance.json. Isolate the scratch
    # copies. The last finalize still publishes the canonical provenance.
    if phase != 'tables':
        result = config.WORK_DIR/'holdout'/phase
    common = ['--sample', 'oos2026', '--months', ','.join(months),
              '--output', out, '--result', result, '--mode', 'rerun']
    if phase == 'prepare':
        sys.path.insert(0, str(P/'code'/MODEL))
        from safety import previous
        prep = sorted(set(months+[m for tm in months for m in previous(tm)]))
        call('05_sensitivity/oos_adapted/build_lags_2026.py', ','.join(m for m in prep if m >= '2026-01'))
        common[3] = ','.join(prep)
        call(MODEL+'prepare.py', *common)
    elif phase == 'B':
        call(MODEL+'fit.py', *common, '--protocol', 'B', '--kind', 'both')
    elif phase == 'tables':
        for script in ('finalize', 'evaluate', 'trading', 'finalize'):
            call(MODEL+script+'.py', *common)
    elif phase == 'A-'+months[index]:
        call(MODEL+'fit.py', *common, '--kind', 'both', '--index', index)
    else:
        raise ValueError(phase)


if __name__ == '__main__':
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('Holdout fits require Slurm')
    run(**json.loads(os.environ['FIN516_TASK_JSON']))
