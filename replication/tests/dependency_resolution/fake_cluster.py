"""Fake cluster helpers for the launcher tests.

The scheduler itself is the fake sbatch/squeue/sacct shim of tests/launcher_dependencies (real executables on PATH).
This module adds what a real cluster does around it: it runs a submitted job (writes the task
receipts a real task.py writes, in the same shape as the receipts of a production run) and lets
Slurm forget a finished job (MinJobAge purge).
"""
import hashlib
import json
import sys
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PACKAGE / 'pipeline'))
sys.path.insert(0, str(PACKAGE / 'tests/launcher_dependencies'))
try:
    import source_scope  # noqa: E402
except ImportError:   # releases before the per-stage source binding
    source_scope = None
import test_launcher_dependencies as base  # noqa: E402

Base, ir, Shim = base.Base, base.ir, base.Shim

OLD_HASH = 'f' * 64


def current_hash(stage):
    return source_scope.numerical_source(stage)['sha256'] if source_scope else 'a' * 64


def receipt_body(task, job, array_job=None, numerical=None, status='succeeded'):
    """A task receipt with the keys of a receipt written by pipeline/task.py in a production run."""
    stage = task['stage']
    return dict(
        stage=stage, task=task, job_id=str(job), array_job_id=str(array_job or job), smoke=False, protocol={},
        protocol_sha256=hashlib.sha256((PACKAGE / 'pipeline/protocol.json').read_bytes()).hexdigest(),
        configuration={}, configuration_sha256='0' * 64,
        numerical_source=dict(stage=stage, sha256=numerical or current_hash(stage), files={}),
        infrastructure_source=dict(sha256='1' * 64, files={}), input_receipts={}, status=status, elapsed_s=1.0, outputs={},
        lock_sha256=hashlib.sha256((PACKAGE / 'requirements.lock').read_bytes()).hexdigest(),
        final_infrastructure_sha256='1' * 64, source_changed_during_task=False, environment_sha256='2' * 64)


def write_receipts(root, node, job, numerical=None, only=None, array=True):
    """What the job submitted for `node` writes when it succeeds: one receipt per task, from the task file the launcher wrote.

    A job array task has its own SLURM_JOB_ID (the first one equals the array id) and the array id in array_job_id.
    """
    tasks = json.loads((Path(root) / 'work/tasks' / (node + '.json')).read_text())
    directory = Path(root) / 'work/receipts'
    directory.mkdir(parents=True, exist_ok=True)
    for k, task in enumerate(tasks):
        if only is not None and k not in only:
            continue
        own = int(job) + (1000 + k if k and array else 0)
        label = node + '.' + task['id'].replace('/', '_')
        (directory / (label + '.json')).write_text(json.dumps(receipt_body(task, own, job, numerical)))


def write_old_receipts(root, node, tasks, job, numerical=OLD_HASH):
    directory = Path(root) / 'work/receipts'
    directory.mkdir(parents=True, exist_ok=True)
    for task in tasks:
        label = node + '.' + task['id'].replace('/', '_')
        (directory / (label + '.json')).write_text(json.dumps(receipt_body(task, job, job, numerical)))
