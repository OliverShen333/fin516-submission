# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import os,sys,subprocess
from pathlib import Path
k=sys.argv[1] if len(sys.argv)>1 else os.environ['SLURM_ARRAY_TASK_ID']
for script,args in [('fit_trees.py',[k]),('fit_window.py',[k]),('eval_mlp.py',['month',k])]:
 subprocess.run([sys.executable,'-u',str(Path(__file__).parent/script)]+args,check=True)
