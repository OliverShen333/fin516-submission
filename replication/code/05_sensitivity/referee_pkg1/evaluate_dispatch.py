# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
from common_ref import *
from evaluate_a import main as a
from formation_b import main as b
from economics_c import main as c
assert_job()
a()
if int(os.environ['SLURM_ARRAY_TASK_ID'])==7:
    b()
    c()
