"""Frozen general23 T1/T3 and gmlp23 M1 month adapters."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import os,sys,ast,types
from legacy import BASE,ROOT,WORK,previous,eventpath,read
import pandas as pd
assert os.environ.get('SLURM_JOB_ID')
kind,m=sys.argv[1:];months=previous(m)+[m]
def cache(mo):return WORK/'general_cache'/f'{mo}.parquet' if mo.startswith('2026') else ROOT.parent/'general_dataset_v2_K5S'/f'{mo}.parquet'
saved=pd.read_parquet
def rd(p,*a,**kw):
 p=__import__('pathlib').Path(p)
 if p.parent==ROOT.parent/'general_dataset_v2_K5S':p=cache(p.stem)
 return read(p,*a,**kw)
pd.read_parquet=rd
if kind=='tree':
 os.environ.update(GWF_OUT='wf_v34_referee_pkg2/import_guard',V18_IMPORTANCE='0',G23_SCALES='bps',G23_WORKERS='2')
 sys.path.insert(0,str(BASE/'code/general23'))
 import fit23 as f
 f.OUT=WORK/'general_tree';f.MONTHS=months
 f.ev.load_dev=lambda cols,ms:pd.concat([read(eventpath(mo),columns=cols) for mo in ms],ignore_index=True)
 src=__import__('inspect').getsource(f.main)
 src=src.replace("assert all('2020-01'<=m<='2025-12' for m in read)","assert all('2025-01'<=m<='2026-11' for m in read)")
 exec(compile(src,'frozen_general23_main','exec'),f.__dict__)
 f.main(0,{'T1','T3'},[5])
else:
 os.environ.update(GWF_OUT='wf_v34_referee_pkg2/import_guard',MLP_THREADS=os.environ.get('SLURM_CPUS_PER_TASK','4'))
 sys.path.insert(0,str(BASE/'code/gmlp23'))
 import run as f
 f.OUT=WORK/'general_mlp';f.MONTHS=months
 f.fit(0,only=('M1',5,'bps'))
