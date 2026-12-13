"""Keep convergence timing logs separate from IC's identically named compute.py."""
import json
import os

from historical import config, run


if __name__ == '__main__':
    task = json.loads(os.environ['FIN516_TASK_JSON'])
    # Only the parent command logger reads this value. Child processes inherit
    # the original environment, including the original FIN516_WORK_DIR.
    config.WORK_DIR = config.WORK_DIR / 'convergence'
    run(task['stage'], task['months'], task['smoke'], task['phase'], task['key'])
