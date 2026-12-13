"""Frozen predictions only; run numerical work inside Slurm."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
"""Write source/method/reconciliation documentation after every output is complete."""
import os,json,hashlib,subprocess
from pathlib import Path
from io import StringIO
import pandas as pd,numpy as np
from legacy import BASE,ROOT,WORK,RESULT
assert os.environ.get('SLURM_JOB_ID')
tb=RESULT/'tables'
a=pd.read_csv(tb/'A_lead_2026.csv');b=pd.read_csv(tb/'B_monthly_2026.csv');c=pd.read_csv(tb/'C_group_retrain_2026.csv');d=pd.read_csv(tb/'D_general_2026.csv');e=pd.read_csv(tb/'E_horizon_2026.csv')
extra=pd.read_csv(tb/'E_horizon_final23_disambiguation.csv');assert len(extra)==20 and np.isfinite(extra[['r2_train','ic']].to_numpy()).all()
rebuilt=pd.read_csv(tb/'E_rebuilt_event_targets.csv').iloc[0];impact=json.loads((tb/'E_historical_impact.json').read_text());assert impact['changed_training_windows_2021_2025']==0 and impact['change_to_2021_2025_r2']==0 and impact['change_to_2021_2025_ic']==0
for name,df,count in [('A',a,72),('B',b,11),('C',c,20),('D',d,36),('E',e,20)]:assert len(df)==count,(name,len(df))
assert not a.duplicated(['sample','version','subset','horizon','target_scale']).any()
assert not b.month.duplicated().any() and b.month.tolist()==[f'2026-{i:02d}' for i in range(1,12)]
assert not c.duplicated(['h','target','drop','subset']).any() and c.valid_r2_draws.eq(9999).all() and c.valid_ic_draws.eq(9999).all()
assert not d.duplicated(['model','leg','z_bin']).any() and d.n.gt(0).all()
assert not e.duplicated(['horizon','target','layer']).any()
for df,cols in [(a,['inc_spot','inc_perp','diff','ratio']),(b,['M1_perp_share','M2_D_median']),(c,['delta_r2','delta_ic','ic_full','ic_drop']),(d,['ic','ic_lo','ic_hi']),(e,['r2_train','ic'])]:assert np.isfinite(df[cols].to_numpy(float)).all()
assert (d.ic_lo<=d.ic_hi).all() and (c.delta_r2_lo<=c.delta_r2_hi).all()
checks=pd.concat([pd.read_csv(p).assign(file=p.name) for p in tb.glob('check_*.csv') if 'pilot' not in p.name]+[pd.read_csv(tb/n).assign(file=n) for n in ['E_cache_repair_qc.csv','E_pilot_repair.csv']],ignore_index=True)
assert checks.passed.all(),checks[~checks.passed]
checks.to_csv(tb/'acceptance_summary.csv',index=False)
