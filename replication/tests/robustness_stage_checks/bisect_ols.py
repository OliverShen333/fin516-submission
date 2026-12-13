"""Trace panel float32 mismatches through coefficients and final dot products."""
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
legacy=importlib.util.module_from_spec(spec);sys.modules['legacy']=legacy;spec.loader.exec_module(legacy)
legacy.WORK=legacy.WORK.with_name(legacy.WORK.name+'_ols_audit')
records=[]


def hook(h,norm,train_ids,test_ids,names,ztr,zte,ytr,g,xty):
    # The adapter intentionally does not cache its fitter in sys.modules.
    spec=importlib.util.spec_from_file_location('panel_solver',directory/'fit_panel.py')
    solver=importlib.util.module_from_spec(spec);spec.loader.exec_module(solver)
    own=solver.layer_groups([],[],[])['FULL1s']
    cols=['intercept']
    for col in own:
        cols.append(col)
        if 'miss_'+col in names:cols.append('miss_'+col)
    std=ztr.std(0)
    idx=[0]+[names.index(c) for c in cols[1:] if std[names.index(c)]>1e-12]
    gs=g[np.ix_(idx,idx)]
    scale='norm' if norm else 'bps'
    refdir=legacy.ROOT/'wf_v9_K5S_roll/tasks'
    coefficients=pd.read_csv(refdir/f'2025-01_h{h}_coef.csv',float_precision='round_trip')
    predictions=pd.read_parquet(refdir/f'2025-01_h{h}_main_preds.parquet')
    assert np.array_equal(test_ids,predictions.event_id)
    for j,leg in enumerate(['cs','cp','diff'] if norm else ['cs','cp']):
        target=f'Y_{leg}_{scale}'
        beta,_=solver.solve_gram(gs,xty[idx,j])
        saved=coefficients[coefficients.target.eq(target)&coefficients.layer.eq('FULL1s')]
        assert saved.term.tolist()==[names[i] for i in idx]
        oldbeta=saved.coef.to_numpy()
        b=zte[:,idx]
        original=predictions[target+'_FULL1s'].to_numpy()
        for label,design,coef in [('current',b,beta),('reference_beta',b,oldbeta),
                                  ('C_order',np.ascontiguousarray(b),beta),
                                  ('F_order',np.asfortranarray(b),beta),
                                  ('reference_C',np.ascontiguousarray(b),oldbeta)]:
            p=design@coef
            rounded=p.astype('float32')
            mismatch=rounded!=original
            absolute=np.abs(p-original.astype(float))
            records.append(dict(horizon=h,target=target,variant=label,
                                beta_max_abs=float(abs(beta-oldbeta).max()),
                                mismatched_predictions=int(mismatch.sum()),
                                float64_vs_serialized_max=float(absolute.max()),
                                float32_max_abs=float(abs(rounded.astype(float)-original).max()),
                                design_F=bool(design.flags.f_contiguous),
                                finite=bool(np.isfinite(p).all())))


legacy.fit('2025-01','panel',audit_hook=hook)
out=Path(os.environ['FIN516_RESULTS_DIR'])/'bisect'
out.mkdir(parents=True,exist_ok=True)
pd.DataFrame(records).to_csv(out/'ols_bisect.csv',index=False)
print(pd.DataFrame(records).to_string(index=False),flush=True)
