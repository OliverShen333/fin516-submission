"""Slurm-only panel horizon/layer bisect, retaining small Gram audit matrices."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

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
base=legacy.WORK
rows=[]


def digest(a):
    return hashlib.sha256(np.asarray(a).tobytes()).hexdigest()


for variant,hs,layers in [('two_full',[1,5],['FULL1s']),
                          ('three_full',[1,5,60],['FULL1s']),
                          ('three_all',[1,5,60],'all')]:
    legacy.WORK=base.with_name(base.name+'_'+variant)
    audit=legacy.WORK/'audit'
    audit.mkdir(parents=True,exist_ok=True)
    def hook(h,norm,train_ids,test_ids,names,ztr,zte,ytr,g,xty):
        key=f'h{h}_'+('norm' if norm else 'bps')
        record=dict(names=names,train_ids=digest(train_ids.astype('U')),
                    test_ids=digest(test_ids.astype('U')),
                    shape=ztr.shape,strides=ztr.strides,dtype=str(ztr.dtype),
                    train_columns=[digest(ztr[:,i]) for i in range(ztr.shape[1])],
                    test_columns=[digest(zte[:,i]) for i in range(zte.shape[1])],
                    target_columns=[digest(ytr[:,i]) for i in range(ytr.shape[1])])
        (audit/(key+'.json')).write_text(json.dumps(record,indent=2))
        np.savez(audit/(key+'.npz'),G=g,XtY=xty)
    legacy.fit('2025-01','panel',horizons=hs,layers=layers,audit_hook=hook)
    for h in [1,5]:
        a=pd.read_parquet(legacy.WORK/'panel/all/2025-01/tasks'/f'2025-01_h{h}_main_preds.parquet')
        b=pd.read_parquet(legacy.ROOT/'wf_v9_K5S_roll/tasks'/f'2025-01_h{h}_main_preds.parquet')
        assert a.event_id.equals(b.event_id)
        for col in a:
            if not col.startswith('Y_'):continue
            error=float(np.max(np.abs(a[col].to_numpy(float)-b[col].to_numpy(float))))
            rows.append(dict(variant=variant,horizon=h,column=col,max_abs_error=error,
                             exact=a[col].equals(b[col]),passed=error<=1e-9))
out=Path(os.environ['FIN516_RESULTS_DIR'])/'bisect'
out.mkdir(parents=True,exist_ok=True)
pd.DataFrame(rows).to_csv(out/'panel_bisect.csv',index=False)
comparison=[]
for key in ['h1_norm','h1_bps','h5_norm','h5_bps']:
    records={v:json.loads((base.with_name(base.name+'_'+v)/'audit'/(key+'.json')).read_text())
             for v in ['two_full','three_full','three_all']}
    for variant in ['three_full','three_all']:
        a=np.load(base.with_name(base.name+'_two_full')/'audit'/(key+'.npz'))
        b=np.load(base.with_name(base.name+'_'+variant)/'audit'/(key+'.npz'))
        comparison.append(dict(key=key,variant=variant,
                               record_equal=records['two_full']==records[variant],
                               G_max_abs=float(abs(a['G']-b['G']).max()),
                               XtY_max_abs=float(abs(a['XtY']-b['XtY']).max())))
(out/'panel_bisect.json').write_text(json.dumps(comparison,indent=2))
print(pd.DataFrame(rows).groupby('variant').agg({'max_abs_error':'max','passed':'all'}).to_string(),flush=True)
print(json.dumps(comparison),flush=True)
