# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import sys,json
from pathlib import Path
sys.path.insert(0,_fin_config.resolve('legacy', 'scripts'))
from signal_io import ROOT,DEV_MONTHS,load_dev
import numpy as np
import pandas as pd
result=Path(_fin_config.resolve('repo', 'results/2026-12-01_missing_data_rule'))
E=load_dev(['event_id','start','month'],DEV_MONTHS[:13]);tr=E.month.isin(DEV_MONTHS[:12]);intr=tr&(E.start<=E.loc[tr,'start'].max()-3600);inte=E.month==DEV_MONTHS[12]
checks=[];bench=[]
for K in [5,1]:
    lag=pd.concat([pd.read_parquet(ROOT/'lags_v4'/f'K{K}'/f'{m}.parquet') for m in DEV_MONTHS[:13]],ignore_index=True)
    assert np.array_equal(E.event_id,lag.event_id)
    for h in [1,5,10,30,60]:
        sel=lag[f'hist_ok_h{h}']&lag.hist_ok_h1
        M=pd.read_csv(ROOT/f'wf_v4_bench_K{K}_2'/'tasks'/f'2021-01_h{h}_metrics.csv')
        assert (M.n_train==int((sel&intr).sum())).all()
        assert (M.n_test==int((sel&inte).sum())).all()
        S=pd.read_csv(ROOT/f'wf_v4_pilot_K{K}'/'summary'/'pooled_r2.csv')
        assert set(['L0','DEV','DRV','DEV_DRV','B1s_own','B1s_oth','B1s','B1s_DRV','B1s_DEV','B1s_DEV_DRV','B1s_DEV_FORM','B1s_DEV_FORM_STATE','FULL1s','FULL1s_AGE'])<=set(S[S.horizon==h].layer)
        checks.append(dict(variant=f'K{K}',horizon=h,n_train=int((sel&intr).sum()),n_test=int((sel&inte).sum()),passed=True))
    for cpu in [2,4]:
        timing=json.loads((ROOT/f'wf_v4_bench_K{K}_{cpu}'/'timing'/'2021-01.json').read_text())
        bench.append(dict(variant=f'K{K}',cpus=cpu,wall_s=timing['wall_s'],peak_rss_mb=timing['peak_rss_mb'],cpu_seconds_allocated=cpu*timing['wall_s']))
(result/'qc_pilot_v4.json').write_text(json.dumps(dict(all_passed=True,checks=checks,benchmarks=bench),indent=2))
print(json.dumps(bench))
