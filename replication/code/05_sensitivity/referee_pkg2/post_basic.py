# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import os,sys,subprocess
from legacy import BASE
assert os.environ.get('SLURM_JOB_ID')
steps=[['tables.py','A'],['tables.py','B'],['tables.py','E'],['c_tables.py','2026-01'],['horizon_final23.py']+[f'2026-{i:02d}' for i in range(2,12)],['horizon_final23.py','summary']]
for args in steps:subprocess.run([sys.executable,str(BASE/'code/referee_pkg2'/args[0])]+args[1:],check=True)
