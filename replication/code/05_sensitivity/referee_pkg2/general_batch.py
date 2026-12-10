"""Within-job sequential month pipeline; no Slurm polling or waiting."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import os,sys,subprocess
from legacy import BASE,WORK
assert os.environ.get('SLURM_JOB_ID')
if os.environ.get('REF2_POSTBASIC')=='1':subprocess.run([sys.executable,str(BASE/'code/referee_pkg2/post_basic.py')],check=True)
for m in sys.argv[1:]:
 subprocess.run([sys.executable,str(BASE/'code/referee_pkg2/general_cache.py'),m],check=True)
 subprocess.run([sys.executable,str(BASE/'code/referee_pkg2/general_models.py'),'tree',m],check=True)
 subprocess.run([_fin_config.resolve('python', ''),str(BASE/'code/referee_pkg2/general_models.py'),'mlp',m],check=True)
