"""data stage stage adapter; run within one Slurm allocation, without nested submission."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import uuid

PACKAGE = Path(__file__).resolve().parents[2]
DATA = PACKAGE/'code/01_data'
LEGACY = PACKAGE/'code/02_events/legacy'
ALL_MONTHS = [f'{year}-{month:02}' for year in range(2020,2027)
              for month in range(1,13) if (year,month)<=(2026,11)]


def command(script, *arguments, env=None):
    argv = ['/usr/bin/time','-v',sys.executable,str(script),*map(str,arguments)]
    print(json.dumps(dict(command=argv)), flush=True)
    subprocess.run(argv, check=True, env=env)


def development_features(months, base_env):
    env = dict(base_env, FIN516_MONTHS=','.join(months))
    for index in range(len(months)):
        task_env = dict(env, SLURM_ARRAY_TASK_ID=str(index))
        command(LEGACY/'stage3_formation.py', 'monthly', env=task_env)
    command(LEGACY/'stage3_formation.py', 'aggregate', env=env)
    for index in range(len(months)):
        command(LEGACY/'stage3_period.py','monthly',env=dict(env,SLURM_ARRAY_TASK_ID=str(index)))
    command(LEGACY/'stage3_period.py','aggregate',env=env)
    command(LEGACY/'stage3_event_features.py','prepare',env=env)
    command(LEGACY/'stage3_funding.py','prepare',env=env)
    for index in range(len(months)):
        task_env = dict(env,SLURM_ARRAY_TASK_ID=str(index))
        command(LEGACY/'stage3_continuous.py','monthly',env=task_env)
        command(LEGACY/'stage3_event_regression.py','extract',env=task_env)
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


def main():
    payload = json.loads(os.environ.get('FIN516_TASK_JSON','{}'))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',default=payload.get('stage'))
    parser.add_argument('--month',default=payload.get('month'))
    parser.add_argument('--market',default=payload.get('market'),choices=['spot','perp'])
    parser.add_argument('--months',nargs='+',default=payload.get('months'))
    parser.add_argument('--smoke',action='store_true',default=payload.get('smoke',False))
    args = parser.parse_args()
    if not args.stage:
        parser.error('--stage or FIN516_TASK_JSON.stage is required')
    if not os.environ.get('SLURM_JOB_ID'):
        parser.error('Numerical data stage adapters must run inside Slurm')
    months = args.months or (['2020-01'] if args.smoke else ALL_MONTHS)
    assert months == sorted(set(months)) and all(m in ALL_MONTHS for m in months)
    dev = [m for m in months if m < '2026']
    ext = [m for m in months if m >= '2026']
    if ext and args.stage in ['E_catalogue','F']:
        assert dev == ALL_MONTHS[:72] and ext == ALL_MONTHS[72:], 'Extension currently requires the complete 83-month range'
    env = dict(os.environ,FIN516_MONTHS=','.join(dev))
    index = int(os.environ.get('FIN516_TASK_ID',os.environ.get('SLURM_ARRAY_TASK_ID','0')))
    month = args.month or months[index % len(months)]
    if args.stage == 'R':
        command(DATA/'raw_inputs.py','--through',months[-1])
    elif args.stage == 'D':
        command(DATA/'legacy'/('ext2026_prices.py' if month >= '2026' else 'all_month_prices.py'),month)
    elif args.stage == 'DA':
        market = args.market or ['spot','perp'][index//len(months)]
        command(DATA/'archive_daily.py',month,'--market',market)
    elif args.stage == 'funding':
        command(DATA/'funding_settlements.py','--through',months[-1])
    elif args.stage in ['E_features','E_outcomes']:
        mode = args.stage.removeprefix('E_')
        if month >= '2026':
            command(LEGACY/'ext2026_stage.py',mode,env=dict(env,SLURM_ARRAY_TASK_ID=str(int(month[-2:]))))
        else:
            command(LEGACY/'stage2_rms_full.py',mode,env=dict(env,SLURM_ARRAY_TASK_ID=str(dev.index(month))))
    elif args.stage == 'E_catalogue':
        command(LEGACY/'stage2_rms_full.py','catalogue',env=env)
        if ext:
            command(LEGACY/'ext2026_catalogue.py',env=env)
    elif args.stage == 'F':
        development_features(dev, env)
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
    elif args.stage == 'FE':
        command(DATA/'fee_inputs.py')
    elif args.stage == 'DS':
        for script in ['catalogue_summary.py','overview_from_raw.py','p81_funding_stats.py',
                       'data_summary/compute.py','data_summary/compute_2026.py','data_summary/compute_dataset.py']:
            command(DATA/script)
    else:
        parser.error('Unknown data stage stage: '+args.stage)


if __name__ == '__main__':
    main()
