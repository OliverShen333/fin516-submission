# Resolve all research paths through the public package configuration.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / 'config.py').is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
_fin_sys.path.insert(0, str(_fin_package.parent))
import os,sys
if sys.argv[1]=='month':
    from replication.code.monthly_v10.month import main
else:
    from replication.code.monthly_v10.stats import main
main(int(os.environ['SLURM_ARRAY_TASK_ID']))
