"""Extend the inherited 5000 OOS draws to 20000 without changing saved draws."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
from common import *
from engine import oos_sample,permutations
def process(k):
 month=MONTHS[k]
 for scale in ['norm','bps']:
  with np.load(OUT/'tasks'/f'{month}_{scale}.npz') as z:
   G=z['G'].sum(0);B=z['B'].sum(0);C=z['C'].sum(0);V=z['V'].sum(0);W=z['W'].sum(0);Z=z['Z'].sum(0);groups=z['groups']
  with np.load(OUT/'tasks'/f'{month}_{scale}_oos.npz') as old:record={key:old[key] for key in old.files}
  pp=permutations(23,20000);extra=oos_sample(G,B,C,V,W,Z,groups,pp[5000:]);record['draws']=np.concatenate([record['draws'],extra]);assert record['draws'].shape==(20000,23,4)
  path=OUT/'tasks'/f'{month}_{scale}_oos20k.npz';assert not path.exists();np.savez_compressed(path,**record)
if __name__=='__main__':
 k=int(os.environ['SLURM_ARRAY_TASK_ID'])
 for j in range(10*k,10*k+10):process(j)
