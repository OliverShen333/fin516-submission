# Resolve all research paths through the public package configuration.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / 'config.py').is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
_fin_sys.path.insert(0, str(_fin_package.parent))
"""Pack fine-grained indicator parts to avoid per-array-element scheduling delay."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
from concurrent.futures import ProcessPoolExecutor
from replication.code.monthly_v10.stats import main
if __name__=='__main__':
    group=int(os.environ['SLURM_ARRAY_TASK_ID']);ids=list(range(group*6,min(group*6+6,72)))
    with ProcessPoolExecutor(max_workers=int(os.environ['SLURM_CPUS_PER_TASK'])) as pool:
        list(pool.map(main,ids))
