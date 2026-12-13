# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import os,sys,subprocess
from pathlib import Path
k=int(sys.argv[1]) if len(sys.argv)>1 else int(os.environ['SLURM_ARRAY_TASK_ID'])
hi,pi=divmod(k,6)
for kind,j in [('period',hi*18+pi*3+d) for d in range(3)]+[('legs',k),('dbin',k)]:
 subprocess.run([sys.executable,'-u',str(Path(__file__).parent/'eval_mlp.py'),kind,str(j)],check=True)
