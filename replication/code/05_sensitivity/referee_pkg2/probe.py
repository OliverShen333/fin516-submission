"""Read-only input assessment; all numerical work runs in Slurm."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import os,json,time
from pathlib import Path
import pyarrow.parquet as pq
import pandas as pd
BASE=Path(_fin_config.resolve('repo', ''))
DER=Path(_fin_config.resolve('data', 'derived'))
ROOT=DER/'signal_dataset_v1'
OUT=BASE/'results/2026-12-06_referee_pkg2'
assert os.environ.get('SLURM_JOB_ID')
data={'job':os.environ['SLURM_JOB_ID'],'general_missing':[],'lags':{},'prices':{}}
for i in range(1,12):
 m=f'2026-{i:02d}'
 if not (DER/'general_dataset_v2_K5S'/f'{m}.parquet').exists():data['general_missing'].append(m)
 p=ROOT/'wf_v30_oos2026/lags/K5'/f'{m}.parquet'
 data['lags'][m]=pq.read_schema(p).names
 p=DER/'stage2_rms_full_v1/features'/f'{m}.parquet'
 data['prices'][m]={'exists':p.exists(),'bytes':p.stat().st_size if p.exists() else None}
times=[json.loads(p.read_text())['wall_s'] for p in (ROOT/'wf_v23_general23/timing').glob('2025-*.json')]
data['general_fit_2025_wall_s']=times
data['general_fit_11month_cpujob_hours']=sum(times)/len(times)*11/3600
(OUT/'tables/input_assessment.json').write_text(json.dumps(data,indent=2))
print(json.dumps(data,indent=2))
