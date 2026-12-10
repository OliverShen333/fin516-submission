"""Frozen K5S general builder with dates, destinations and extension sources adapted."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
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
src=(BASE/'code/general_v14/build.py').read_text()
src=src.replace("OUT=D/'general_dataset_v2_K5S'",'OUT=ADAPTER_OUT')
src=src.replace("k=int(sys.argv[1]) if len(sys.argv)>1 else int(os.environ['SLURM_ARRAY_TASK_ID'])",'k=ADAPTER_INDEX')
src=src.replace('1767225600000','1796083200000').replace('1767225600','1796083200').replace('1767225599','1796083199')
# Original old-grid parity assertions need a pre-existing v1 cache; no 2026 cache exists.
src=src.replace("old=pd.read_parquet(D/'general_dataset_v1'/f'{mo}.parquet',columns=['grid5','event'])", "old=out[['grid5','event']].copy() if mo.startswith('2026') else pd.read_parquet(D/'general_dataset_v1'/f'{mo}.parquet',columns=['grid5','event'])")
tree=ast.parse(src)
class Adapt(ast.NodeTransformer):
 def visit_Assert(self,n):
  s=ast.unparse(n.test)
  return None if 'DEV_MONTHS ==' in s or '0 <= k < 72' in s else n
 def visit_ImportFrom(self,n):
  return None if n.module=='signal_io' else n
tree=Adapt().visit(tree)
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
ns={'ADAPTER_OUT':out,'ADAPTER_INDEX':k,'DEV_MONTHS':months,'load_dev':lambda cols,months:pd.concat([read(eventpath(mo),columns=cols) for mo in months],ignore_index=True)}
exec(compile(ast.fix_missing_locations(tree),'frozen_general_v14_build','exec'),ns)
checks=[]
if m.startswith('2025'):
 a=READ(out/f'{m}.parquet');b=READ(ROOT.parent/'general_dataset_v2_K5S'/f'{m}.parquet')
 assert list(a.columns)==list(b.columns) and len(a)==len(b)
 for col in a:
  if pd.api.types.is_numeric_dtype(a[col]):
   x=a[col].to_numpy(float);y=b[col].to_numpy(float);error=float(np.nanmax(abs(x-y),initial=0));passed=bool(np.isclose(x,y,atol=1e-9,rtol=0,equal_nan=True).all())
  else:error=0.;passed=a[col].equals(b[col])
  checks.append(dict(column=col,max_error=error,passed=passed))
 assert all(c['passed'] for c in checks),checks
(out/f'{m}_timing.json').write_text(json.dumps(dict(month=m,job=os.environ['SLURM_JOB_ID'],wall_s=time.perf_counter()-t,checks=checks),indent=2))
