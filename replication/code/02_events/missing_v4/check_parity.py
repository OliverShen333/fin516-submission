"""Compare January 2021 strict numerical metrics to existing fast-template output."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import analytic as _parity
import sys,json
sys.path.insert(0,_fin_config.resolve('legacy', 'scripts'))
from signal_io import ROOT
import numpy as np
import pandas as pd
from pathlib import Path
result=Path(_fin_config.resolve('repo', 'results/2026-12-01_missing_data_rule'))
details=[]
for h in [1,5,10,30,60]:
    old=pd.concat([pd.read_csv(ROOT/d/'tasks'/f'2021-01_h{h}_metrics.csv') for d in ['wf_v3_fast','wf_v3_layers2']],ignore_index=True).drop_duplicates(['rule','horizon','target','layer'])
    new=pd.read_csv(ROOT/'wf_v4_parity'/'tasks'/f'2021-01_h{h}_metrics.csv')
    old=old[old.rule=='strict'].set_index(['rule','horizon','target','layer']).sort_index()
    new=new.set_index(['rule','horizon','target','layer']).sort_index()
    assert old.index.equals(new.index)
    for c in ['n_train','n_test','sse','sst','oos_r2','r2_in','ic_in','ic_rank_in','ic','ic_rank']:
        a=old[c].to_numpy(float);b=new[c].to_numpy(float)
        error=float(np.nanmax(np.abs(a-b))) if np.isfinite(a-b).any() else 0.
        passed=bool(_parity.matches(old[c],new[c],column=c))
        details.append(dict(horizon=h,metric=c,max_absolute_difference=error,passed=passed))
report=dict(all_passed=all(x['passed'] for x in details),details=details)
(result/'qc_parity_v4.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))
assert report['all_passed']
