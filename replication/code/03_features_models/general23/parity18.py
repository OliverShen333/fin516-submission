# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import sys,numpy as np,pandas as pd
from pathlib import Path
B=Path(_fin_config.resolve('data', 'derived/signal_dataset_v1'))
def parity(out,mo):
    a=pd.read_parquet(B/out/'preds'/f'{mo}.parquet');b=pd.read_parquet(B/'wf_v14_z_bins/preds'/f'{mo}.parquet')
    assert np.array_equal(a.clock.to_numpy(),b.clock.to_numpy())
    rows=[]
    for h in [1,5]:
        for leg in ['cs','cp']:
            for s in ['bps','norm']:
                k=f'h{h}_{leg}_{s}';x=a[f'{k}_L0'].to_numpy();r=b[f'{k}_A'].to_numpy()
                d=np.abs(x.astype(float)-r.astype(float));rel=d/np.maximum(np.abs(r.astype(float)),1e-300)
                rows.append(dict(month=mo,horizon=h,leg=leg,scale=s,n=len(x),max_abs_diff_float32=d.max(),max_rel=rel.max(),n_differ=int((x!=r).sum()),y_equal=bool(np.array_equal(a[k+'_y'].to_numpy(),b[k+'_y'].to_numpy()))))
    return pd.DataFrame(rows)
if __name__=='__main__':
    print(parity(sys.argv[1],sys.argv[2]).to_string())
