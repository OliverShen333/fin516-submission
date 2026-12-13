"""Audit administrative sample-end targets without altering qualification rules."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import os
import numpy as np
import pandas as pd
from event_def_pipeline import VARIANTS,variant_root,RES
assert os.environ.get('SLURM_JOB_ID')
rows=[];details=[]
for v in VARIANTS:
    d=pd.read_parquet(variant_root(v)/'events/2026-11.parquet',columns=['event_id','start','hist_ok_h1','driver','ys_h5','yp_h5'])
    q=d[d.hist_ok_h1&d.driver.ne('balanced')]
    bad=~np.isfinite(q[['ys_h5','yp_h5']]).all(axis=1)
    rows.append(dict(variant=v,n_history_qualified_dominant=len(q),nonfinite_h5_targets=int(bad.sum()),last_event_start=int(q.start.max()),job=os.environ['SLURM_JOB_ID']))
    details.extend(dict(variant=v,**r) for r in q.loc[bad].to_dict('records'))
pd.DataFrame(rows).to_csv(RES/'tables/sample_end_audit.csv',index=False)
if details:pd.DataFrame(details).to_csv(RES/'tables/sample_end_nonfinite_events.csv',index=False)
print(pd.DataFrame(rows).to_string(index=False),flush=True)
