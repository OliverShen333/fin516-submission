"""Bounded stage driver: all outputs originate in this run; no reference reads."""
import json
import os
from pathlib import Path
import subprocess
import sys

PACKAGE = Path(__file__).resolve().parents[2]
months = os.environ['FIN516_MONTHS'].split(',')
legacy = PACKAGE/'code/02_events/legacy'


def stage(script, mode, index=None):
    env = dict(os.environ)
    if index is not None:
        env['SLURM_ARRAY_TASK_ID'] = str(index)
    command = ['/usr/bin/time', '-v', sys.executable, str(legacy/script)]
    if mode:
        command.append(mode)
    subprocess.run(command, env=env, check=True)


for index, month in enumerate(months):
    stage('stage2_rms_full.py', 'features', index)
stage('stage2_rms_full.py', 'catalogue')
for index, month in enumerate(months):
    stage('stage2_rms_full.py', 'outcomes', index)
    stage('stage3_formation.py', 'monthly', index)
stage('stage3_formation.py', 'aggregate')
for index, month in enumerate(months):
    stage('stage3_period.py', 'monthly', index)
stage('stage3_period.py', 'aggregate')
stage('stage3_event_features.py', 'prepare')
stage('stage3_funding.py', 'prepare')
for index, month in enumerate(months):
    stage('stage3_continuous.py', 'monthly', index)
    stage('stage3_event_regression.py', 'extract', index)
stage('stage3_continuous.py', 'prepare')
stage('signal_dataset_build.py', '')
for index, month in enumerate(months):
    stage('signal_lags_build.py', str(index))
print(json.dumps(dict(months=months, status='complete')))
