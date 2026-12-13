"""Split independent development passes. Keep chronological joins and lag publication ordered."""
import importlib
import json
import os
from pathlib import Path
import sys
import uuid

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE.parent))
owner = importlib.import_module('replication.code.01_data.run_stage')
LEGACY, command = owner.LEGACY, owner.command
BASE = 'data:derived/'
EDA = 'data:eda/events/stage2_rms_full/'


def records(months, smoke):
    dev = [m for m in months if m < '2026']
    tasks = []
    previous = []

    def phase(name, targets, monthly=False):
        nonlocal previous
        current = []
        for month in dev if monthly else [None]:
            identity = name+'-'+month if monthly else name
            current.append(identity)
            payload = dict(stage='F', phase=name, months=months, smoke=smoke, month=month)
            tasks.append(dict(id=identity, commands=[['pipeline/formation.py']], payload=payload,
                              outputs=targets, depends=previous, capture_changes=not monthly))
        previous = current

    formation = BASE+'stage3_formation_v1'
    period = BASE+'stage3_period_v1'
    continuous = BASE+'stage3_continuous_v1'
    regression = BASE+'stage3_event_regression_v1'
    phase('formation', [formation], True)
    phase('anchors', [formation, EDA+'formation'])
    phase('period', [period], True)
    phase('joins', [period, EDA+'period', BASE+'stage3_event_features_v1',
                    BASE+'stage3_funding_v1', EDA+'funding'])
    phase('extract', [continuous+'/formation', regression], True)
    phase('publish', [continuous, BASE+'signal_dataset_v1', formation, period, regression,
                      BASE+'stage3_funding_v1'])
    return tasks


def run(stage, phase, months, smoke, month):
    if stage != 'F' or not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('F requires Slurm')
    if not months or months != sorted(set(months)) or not set(months) <= set(owner.ALL_MONTHS):
        raise ValueError('Invalid calendar')
    dev = [m for m in months if m < '2026']
    ext = [m for m in months if m >= '2026']
    if ext and months != owner.ALL_MONTHS:
        raise ValueError('Extension requires all 83 months')
    env = dict(os.environ, FIN516_MONTHS=','.join(dev))
    if month is not None:
        env['SLURM_ARRAY_TASK_ID'] = str(dev.index(month))
    if phase in ('formation', 'period'):
        command(LEGACY/f'stage3_{phase}.py', 'monthly', env=env)
    elif phase == 'anchors':
        command(LEGACY/'stage3_formation.py', 'aggregate', env=env)
    elif phase == 'joins':
        command(LEGACY/'stage3_period.py', 'aggregate', env=env)
        command(LEGACY/'stage3_event_features.py', 'prepare', env=env)
        command(LEGACY/'stage3_funding.py', 'prepare', env=env)
    elif phase == 'extract':
        command(LEGACY/'stage3_continuous.py', 'monthly', env=env)
        command(LEGACY/'stage3_event_regression.py', 'extract', env=env)
    elif phase == 'publish':
        publish(dev, env)
        if ext:
            for month in ext:
                command(LEGACY/'ext2026_stage.py','formation',env=dict(env,SLURM_ARRAY_TASK_ID=str(int(month[-2:]))))
            command(LEGACY/'ext2026_formation_aggregate.py',env=env)
            for month in ext:
                task_env=dict(env,SLURM_ARRAY_TASK_ID=str(int(month[-2:])))
                for stage in ['period','continuous','extract']:
                    command(LEGACY/'ext2026_stage.py',stage,env=task_env)
            command(LEGACY/'ext2026_funding.py',env=env)
            command(LEGACY/'ext2026_signal_build.py',env=env)
    else:
        raise ValueError(phase)


def publish(months, env):
    command(LEGACY/'stage3_continuous.py','prepare',env=env)
    command(LEGACY/'signal_dataset_build.py',env=env)
    lag_staging = 'lags_v4_stage_' + uuid.uuid4().hex
    for index in range(len(months)):
        command(LEGACY/'signal_lags_build.py',index,env=env)
        command(PACKAGE/'code/02_events/missing_v4/build_lags_v4.py',index,env=dict(env,LAGS_OUT=lag_staging))
    # The legacy lag builder refuses overwrite. Generate a new transaction,
    # then publish only complete files; a failed transaction remains inspectable.
    root = Path(env['FIN516_DATA_DIR'])/'derived/signal_dataset_v1'
    staging = root/lag_staging
    for source in sorted(staging.rglob('*')):
        if source.is_file():
            target = root/'lags_v4'/source.relative_to(staging)
            target.parent.mkdir(parents=True,exist_ok=True)
            source.replace(target)
    for directory in sorted(staging.rglob('*'),key=lambda p:len(p.parts),reverse=True):
        directory.rmdir()
    staging.rmdir()


if __name__ == '__main__':
    run(**json.loads(os.environ['FIN516_TASK_JSON']))
