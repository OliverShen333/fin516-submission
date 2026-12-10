# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import os,sys
from legacy import fit,check
assert os.environ.get('SLURM_JOB_ID')
for m in sys.argv[1:]:
 for group in ['perp_dominant','spot_dominant']:fit(m,'lead',group)
 fit(m,'panel');fit(m,'horizon')
