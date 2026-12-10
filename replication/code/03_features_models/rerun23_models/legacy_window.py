# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
from common import *
from reproduce import bpath,cfit
if __name__=='__main__':
 k=int(sys.argv[1]) if len(sys.argv)>1 else int(os.environ['SLURM_ARRAY_TASK_ID'])
 assert 0<=k<60
 # Both registered implementations consume the same event/lag files. Read each
 # file once, retaining their requested column order on every returned view.
 cache={};read_parquet=pd.read_parquet
 def cached_read(path,*args,columns=None,**kwargs):
  key=str(path)
  if key not in cache:cache[key]=read_parquet(path,*args,**kwargs)
  return cache[key].loc[:,columns].copy() if columns is not None else cache[key].copy()
 pd.read_parquet=cached_read
 assert pd.read_csv(OUT/'checks/B_path_0.csv').passed.all()
 assert bpath(k+1)
 if k:
  assert cfit(k)
 else:
  assert pd.read_csv(OUT/'checks/C_metrics_2021-01_5.csv').passed.all()
 print('LEGACY_WINDOW_PASS',k,flush=True)
