"""Frozen K5S general builder with dates, destinations and extension sources adapted."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import analytic as _parity
import ast,os,sys,json,time,fcntl
import numpy as np,pandas as pd
from legacy import BASE,ROOT,WORK,RESULT,eventpath,read,READ
assert os.environ.get('SLURM_JOB_ID')
m=sys.argv[1];t=time.perf_counter()
out=WORK/'general_cache';out.mkdir(parents=True,exist_ok=True)
lock=(out/f'{m}.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX)
if (out/f'{m}.parquet').exists():
 print('CACHE_EXISTS',m,flush=True)
 raise SystemExit(0)
months=[str(p) for p in pd.period_range('2020-01','2026-11',freq='M')];k=months.index(m)
from general_builder import build
def rd(path,*args,**kw):
 p=__import__('pathlib').Path(path)
 if m.startswith('2026') and p==ROOT.parent/'stage3_funding_v1/funding.parquet':
  return READ(ROOT/'ext2026/funding_ext2026.parquet',*args,**kw)
 if m.startswith('2026') and p==ROOT.parent/'stage3_formation_v1/formation_rms2.parquet':
  cols=kw.get('columns');old=READ(p,columns=cols)
  parts=[old]+[READ(ROOT.parent/'stage3_formation_v1'/f'{mo}_rms2.parquet',columns=cols) for mo in months if '2026-01'<=mo<=m]
  return pd.concat(parts,ignore_index=True)
 return read(p,*args,**kw)
pd.read_parquet=rd
build(out,k,months,lambda cols,months:pd.concat([read(eventpath(mo),columns=cols) for mo in months],ignore_index=True))
checks=[]
if m.startswith('2025'):
 a=READ(out/f'{m}.parquet');b=READ(ROOT.parent/'general_dataset_v2_K5S'/f'{m}.parquet')
 assert list(a.columns)==list(b.columns) and len(a)==len(b)
 for col in a:
  if pd.api.types.is_numeric_dtype(a[col]):
   x=a[col].to_numpy(float);y=b[col].to_numpy(float);error=float(np.nanmax(abs(x-y),initial=0));passed=bool(_parity.close(a[col],b[col],column=col).all())
  else:error=0.;passed=a[col].equals(b[col])
  checks.append(dict(column=col,max_error=error,passed=passed))
 assert all(c['passed'] for c in checks),checks
(out/f'{m}_timing.json').write_text(json.dumps(dict(month=m,job=os.environ['SLURM_JOB_ID'],wall_s=time.perf_counter()-t,checks=checks),indent=2))
