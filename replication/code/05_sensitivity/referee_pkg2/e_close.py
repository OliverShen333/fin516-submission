"""E-only final aggregation followed by joint read-only acceptance and documentation."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import os,sys,subprocess
from legacy import BASE
assert os.environ.get('SLURM_JOB_ID')
for name in ['e_finish.py','finalize.py']:subprocess.run([sys.executable,str(BASE/'code/referee_pkg2'/name)],check=True)
