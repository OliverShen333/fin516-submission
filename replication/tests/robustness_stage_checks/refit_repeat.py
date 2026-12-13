"""Repeat the full one-window explicit fits in a second writable work root."""
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

assert os.environ.get('SLURM_JOB_ID')
package=Path(__file__).resolve().parents[2]
directory=package/'code/05_sensitivity/referee_pkg2'
sys.path.insert(0,str(directory))
spec=importlib.util.spec_from_file_location('legacy',directory/'legacy.py')
legacy=importlib.util.module_from_spec(spec)
sys.modules['legacy']=legacy
spec.loader.exec_module(legacy)
before=legacy.WORK
legacy.WORK=before.with_name(before.name+'_repeat')
rows=[]
for mode,group,hs in [('lead','spot_dominant',[1,5]),('panel','all',[1,5]),('horizon','all',[1,5,10,30,60])]:
    started=time.perf_counter()
    legacy.fit('2025-01',mode,group)
    for h in hs:
        rel=Path(mode)/group/'2025-01/tasks'/f'2025-01_h{h}_main_preds.parquet'
        a=pd.read_parquet(before/rel)
        b=pd.read_parquet(legacy.WORK/rel)
        passed=a.equals(b)
        rows.append(dict(mode=mode,group=group,h=h,rows=len(a),passed=passed,
                         seconds=time.perf_counter()-started))
        assert passed,(mode,h)
out=Path(os.environ['FIN516_RESULTS_DIR'])/'repeat'
out.mkdir(parents=True,exist_ok=True)
pd.DataFrame(rows).to_csv(out/'refit_repeat.csv',index=False)
(out/'refit_repeat.json').write_text(json.dumps(dict(job=os.environ['SLURM_JOB_ID'],passed=True,cells=len(rows)),indent=2))
print('REFIT_REPEAT_PASS',len(rows),flush=True)
