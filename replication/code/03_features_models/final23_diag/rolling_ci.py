# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
from common import *
from engine import bootstrap
def main():
 k=int(os.environ['SLURM_ARRAY_TASK_ID'])
 for m in MONTHS[k*10:k*10+10]:
  frame=pd.read_csv(OUT/'tasks'/f'{m}_attrib.csv')
  for scale in ['norm','bps']:
   with np.load(OUT/'tasks'/f'{m}_{scale}.npz') as z:ci=bootstrap(z['G'],z['B'],z['C'],z['owners'],FULL,reps=9999,block=3)
   for j,f in enumerate(FULL):
    for t,(h,leg) in enumerate([(5,'cs'),(5,'cp'),(1,'cs'),(1,'cp')]):
     mask=(frame.scale==scale)&(frame.feature==f)&(frame.h==h)&(frame.target==f'Y_{leg}_{scale}');assert mask.sum()==1;frame.loc[mask,'u_lo']=ci[0,j,t];frame.loc[mask,'u_hi']=ci[1,j,t]
  p=OUT/'tasks'/f'{m}_attrib_ci.csv';assert not p.exists();frame.to_csv(p,index=False);print('ROLLING_CI',m,flush=True)
if __name__=='__main__':main()
