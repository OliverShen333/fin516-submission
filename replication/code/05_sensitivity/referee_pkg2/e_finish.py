"""Frozen predictions only; run numerical work inside Slurm."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import analytic as _parity
"""Replace only E's h60 cells after exact-cache and Jan/Feb pilot approval gates."""
import os,json,hashlib,shutil
import numpy as np,pandas as pd
from legacy import WORK,RESULT,READ
assert os.environ.get('SLURM_JOB_ID')
tb=RESULT/'tables';qc=pd.read_csv(tb/'E_cache_repair_qc.csv');pilot=pd.read_csv(tb/'E_pilot_repair.csv')
assert qc.passed.all() and qc.max_abs_error.le(1e-9).all() and pilot.passed.all()
protected=json.loads((tb/'E_protected_file_hashes.json').read_text())
for name,expected in protected.items():assert hashlib.sha256(__import__('pathlib').Path(name).read_bytes()).hexdigest()==expected,name
checks=[]
for variant,name in [('legacy','E_horizon_2026.csv'),('final23','E_horizon_final23_disambiguation.csv')]:
 path=tb/name;backup=tb/(path.stem+'_before_repair.csv')
 if not backup.exists():shutil.copyfile(path,backup)
 original=pd.read_csv(backup,float_precision='round_trip');updated=original.copy()
 for scale in ['norm','bps']:
  for leg in ['cs','cp']:
   target=f'Y_{leg}_{scale}';frames=[]
   for i in range(1,12):
    m=f'2026-{i:02d}'
    if variant=='legacy':
     old=READ(WORK/'horizon/all'/m/'tasks'/f'{m}_h60_main_preds.parquet');new=READ(WORK/'horizon_repaired/all'/m/'tasks'/f'{m}_h60_main_preds.parquet')
     actual,pred,l0=[target+s for s in ['_actual','_FULL1s','_L0']]
    else:
     old=READ(WORK/'horizon_final23'/m/f'h60_{target}.parquet');new=READ(WORK/'horizon_final23_repaired'/m/f'h60_{target}.parquet');actual,pred,l0='actual','prediction','l0'
    assert old.event_id.equals(new.event_id),(m,variant,target,'sample')
    assert _parity.matches(old[actual].to_numpy(),new[actual].to_numpy()),(m,variant,target,'test targets')
    assert np.isfinite(new[[actual,pred,l0]].to_numpy()).all(),(m,variant,target,'finite')
    checks.append(dict(variant=variant,month=m,target=target,n=len(new),event_ids_unchanged=True,test_targets_exact=True,nonfinite_predictions=0,passed=True))
    frames.append(new[[actual,pred,l0]].rename(columns={actual:'y',pred:'p',l0:'l0'}))
   all_=pd.concat(frames,ignore_index=True);y=all_.y.to_numpy();p=all_.p.to_numpy();l0_=all_.l0.to_numpy()
   row=updated.horizon.eq(60)&updated.target.eq(target);assert row.sum()==1 and int(updated.loc[row,'n'].iloc[0])==len(all_)
   updated.loc[row,'r2_train']=1-np.square(y-p).astype(float).sum()/np.square(y-l0_).astype(float).sum();updated.loc[row,'ic']=np.corrcoef(y.astype(float),p.astype(float))[0,1]
 assert original.loc[original.horizon.ne(60)].equals(updated.loc[updated.horizon.ne(60)]),'other horizons'
 assert np.isfinite(updated[['r2_train','ic']].to_numpy()).all()
 updated.to_csv(path,index=False)
pd.DataFrame(checks).to_csv(tb/'check_E_repair_full.csv',index=False)
for name,expected in protected.items():assert hashlib.sha256(__import__('pathlib').Path(name).read_bytes()).hexdigest()==expected,name
(tb/'E_repair_finish.json').write_text(json.dumps(dict(job=os.environ['SLURM_JOB_ID'],changed_columns=['ys_h60','yp_h60'],changed_event='rms2_1767225564',changed_horizon=60,other_horizons_unchanged=True,all_protected_files_byte_unchanged=True,checks=len(checks)),indent=2))
print('E_REPAIR_FULL_PASS',len(checks))
