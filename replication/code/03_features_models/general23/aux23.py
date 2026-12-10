# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import os
from fit23 import main
k=[5,29,53][int(os.environ['SLURM_ARRAY_TASK_ID'])]
old=os.environ.get('G23_OLD')=='1'
main(k,set(['T1','T2','T3']) if old else set(['T1']),[5],not old)
