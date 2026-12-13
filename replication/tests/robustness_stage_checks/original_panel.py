"""Run an explicitly supplied original panel source with redirected signal I/O.

Test-only: the original source is never installed or used by the public producer.
"""
import argparse
import json
import os
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd

assert os.environ.get('SLURM_JOB_ID')
p=argparse.ArgumentParser()
p.add_argument('--original',type=Path,required=True)
args=p.parse_args()
root=Path(os.environ['FIN516_DATA_DIR'])/'derived/signal_dataset_v1'
months=[f'{y}-{m:02d}' for y in range(2020,2026) for m in range(1,13)]
def load(columns=None,months=None):
    return pd.concat([pd.read_parquet(root/('dev' if m<'2025' else 'lockbox_2025')/(m+'.parquet'),columns=columns)
                      for m in months],ignore_index=True)
sys.modules['signal_io']=SimpleNamespace(ROOT=root,DEV_MONTHS=months,load_dev=load)
os.environ['WF_OUT']='wf_v9_original_panel_audit'
for name in ['WF_LAYERS','V9_HORIZONS','V9_MODE','WF_PARITY','V9_OLD_K5']:
    os.environ.pop(name,None)
sys.argv=[str(args.original),'48']
runpy.run_path(str(args.original),run_name='__main__')
rows=[]
for h in [1,5,60]:
    a=pd.read_parquet(root/'wf_v9_original_panel_audit/tasks'/f'2025-01_h{h}_main_preds.parquet')
    b=pd.read_parquet(root/'wf_v9_K5S_roll/tasks'/f'2025-01_h{h}_main_preds.parquet')
    assert a.event_id.equals(b.event_id)
    for col in a:
        if not col.startswith('Y_'):continue
        error=float(abs(a[col].to_numpy(float)-b[col].to_numpy(float)).max())
        rows.append(dict(horizon=h,column=col,max_abs_error=error,passed=error<=1e-9))
out=Path(os.environ['FIN516_RESULTS_DIR'])/'bisect'
out.mkdir(parents=True,exist_ok=True)
pd.DataFrame(rows).to_csv(out/'original_source_comparison.csv',index=False)
print(pd.DataFrame(rows).groupby('horizon').agg({'max_abs_error':'max','passed':'all'}).to_string(),flush=True)
