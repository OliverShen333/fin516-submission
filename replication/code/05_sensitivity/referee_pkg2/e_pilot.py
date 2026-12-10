"""Jan must stay unchanged; Feb must restore finite predictions without row changes."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import os,json,hashlib
import numpy as np,pandas as pd
from legacy import WORK,ROOT,BASE,RESULT,READ
assert os.environ.get('SLURM_JOB_ID')
checks=[]
for m in ['2026-01','2026-02']:
 for variant in ['legacy','final23']:
  for scale in ['norm','bps']:
   for leg in ['cs','cp']:
    t=f'Y_{leg}_{scale}'
    if variant=='legacy':
     old=READ(WORK/'horizon/all'/m/'tasks'/f'{m}_h60_main_preds.parquet');new=READ(WORK/'horizon_repaired/all'/m/'tasks'/f'{m}_h60_main_preds.parquet');columns=[t+'_actual',t+'_L0',t+'_FULL1s']
    else:
     old=READ(WORK/'horizon_final23'/m/f'h60_{t}.parquet');new=READ(WORK/'horizon_final23_repaired'/m/f'h60_{t}.parquet');columns=['actual','l0','prediction']
    assert old.event_id.equals(new.event_id),(m,variant,t,'event_ids')
    for j,col in enumerate(columns):
     x=old[col].to_numpy();y=new[col].to_numpy();unchanged=m=='2026-01' or j==0
     err=float(np.max(abs(x-y),initial=0)) if unchanged else np.nan
     passed=bool(np.isfinite(y).all() and (err<=1e-9 if unchanged else (~np.isfinite(x)).all()))
     checks.append(dict(month=m,variant=variant,target=t,column=col,n=len(new),event_ids_unchanged=True,old_nonfinite=int((~np.isfinite(x)).sum()),new_nonfinite=int((~np.isfinite(y)).sum()),max_abs_error=err,unchanged_expected=unchanged,passed=passed));assert passed,checks[-1]
pd.DataFrame(checks).to_csv(RESULT/'tables/E_pilot_repair.csv',index=False)
print('PILOT_PASS',len(checks),'max unchanged error',max(r['max_abs_error'] for r in checks if r['unchanged_expected']))
paths=[RESULT/'tables'/n for n in ['A_lead_2026.csv','B_monthly_2026.csv','C_group_retrain_2026.csv','D_general_2026.csv']]+[ROOT/'lags_v4/K5/2025-12.parquet',ROOT/'wf_v4_K5/tasks/2025-12_h60_main_preds.parquet',ROOT/'wf_v26_supp23/monthly/2025-12_h60.parquet',BASE/'results/2026-12-01_missing_data_rule/summary/K5/pooled_r2.csv',BASE/'results/2026-12-05_supp23_horizon_composition/tables/horizon_decay_o23.csv']
(RESULT/'tables/E_protected_file_hashes.json').write_text(json.dumps({str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},indent=2))
