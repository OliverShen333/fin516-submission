"""Run one job in a process group tied to the daemon's control pipe."""
import json
import os
import resource
import signal
import subprocess
import sys
from threading import Thread

from common import output_path


def terminate_with_daemon():
    # The daemon holds the only write end. A crash also closes it.
    os.read(0, 1)
    os.killpg(0, signal.SIGKILL)


def main():
    # Do not run the script before the daemon has persisted its RUNNING state.
    line = sys.stdin.buffer.readline()
    if not line:
        return
    job, task = json.loads(line)
    Thread(target=terminate_with_daemon, daemon=True).start()
    environment = job['environment']
    environment.update(
        SLURM_JOB_ID=str(task['id']), SLURM_JOB_NAME=job['name'],
        SLURM_CPUS_PER_TASK=str(job['cpus']), SLURM_MEM_PER_NODE=str(job['memory']),
        SLURM_SUBMIT_DIR=job['cwd'], SLURM_SUBMIT_HOST=job['host'],
        SLURM_JOB_NUM_NODES='1', SLURM_NNODES='1', SLURM_NTASKS='1',
        SLURM_JOB_NODELIST=job['host'], SLURM_NODELIST=job['host'],
        SLURM_JOB_PARTITION=job['partition'],
        SLURM_TMPDIR=job['tmpdir'],
    )
    if task['index'] is not None:
        indices = [row['index'] for row in job['tasks']]
        environment.update(SLURM_ARRAY_JOB_ID=str(job['id']), SLURM_ARRAY_TASK_ID=str(task['index']),
                           SLURM_ARRAY_TASK_MIN=str(min(indices)), SLURM_ARRAY_TASK_MAX=str(max(indices)),
                           SLURM_ARRAY_TASK_COUNT=str(len(indices)))
    output = output_path(job, task, 'output')
    error = output_path(job, task, 'error')
    code = 1
    try:
        with output.open('ab') as stdout, error.open('ab') as stderr:
            try:
                child = subprocess.Popen(job['command'], stdin=subprocess.DEVNULL, stdout=stdout,
                                         stderr=stderr, cwd=job['cwd'], env=environment)
                _, status, usage = os.wait4(child.pid, 0)
                code = child.returncode = os.waitstatus_to_exitcode(status)
                peak = usage.ru_maxrss // (1024 if sys.platform == 'darwin' else 1)
            except OSError as exc:
                stderr.write(f'Local scheduler: {exc}\n'.encode())
                peak = 0
    except OSError as exc:
        print(f'Local scheduler: {exc}', file=sys.stderr)
        peak = 0
    print(json.dumps([code, peak]), flush=True)


if __name__ == '__main__':
    main()
