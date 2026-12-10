"""Only approved E h60 refits; independent new output paths for both variants."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import os,sys
assert os.environ.get('SLURM_JOB_ID')
os.environ['REF2_REPAIR_E']='1'
from legacy import fit
from horizon_final23 import fit as final23
for m in sys.argv[1:]:
 fit(m,'horizon_repaired')
 final23(m,repair=True)
