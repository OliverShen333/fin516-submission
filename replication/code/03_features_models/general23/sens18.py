"""T1 sampled vs unsampled training: per validation month and coarse |z| bin (grid5 rows), h=5, bp and sigma scale. Point estimates."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import numpy as np,pandas as pd
from pathlib import Path
B=Path(_fin_config.resolve('data', 'derived/signal_dataset_v1'))
RES=Path(_fin_config.resolve('repo', 'results/2026-12-05_general23'))
MON=['2021-06','2023-06','2025-06'];CL=['[0,1)','[1,2)','[2,3)','[3,4)','[4,6)','[6,inf)']
def main():
    rows=[]
    for mo in MON:
        a=pd.read_parquet(B/'wf_v23_general23/preds'/f'{mo}.parquet');b=pd.read_parquet(B/'wf_v23_general23_nosample/preds'/f'{mo}.parquet')
        assert np.array_equal(a.clock.to_numpy(),b.clock.to_numpy());g=a.grid5.to_numpy(bool);bn=np.searchsorted([1,2,3,4,6],np.abs(a.z.to_numpy()),side='right')
        for s in ['bps','norm']:
            for leg in ['cs','cp']:
                key=f'h5_{leg}_{s}';y=a[key+'_y'].to_numpy(float)
                for i,lab in enumerate(CL):
                    m=g&(bn==i);yy=y[m]
                    out=dict(month=mo,scale=s,leg=leg,bin=lab,n=int(m.sum()))
                    for name,df in [('sampled',a),('unsampled',b)]:
                        x=df[key+'_T1'].to_numpy(float)[m];out[f'ic_{name}']=np.corrcoef(x,yy)[0,1];out[f'r2_{name}']=1-np.sum((yy-x)**2)/np.sum((yy-yy.mean())**2)
                    out['ic_diff']=out['ic_unsampled']-out['ic_sampled'];out['r2_diff']=out['r2_unsampled']-out['r2_sampled'];rows.append(out)
    d=pd.DataFrame(rows);d.to_csv(RES/'tables/sensitivity_nosample.csv',index=False);print(d.groupby(['scale','bin'])[['ic_sampled','ic_unsampled','ic_diff','r2_diff']].mean().round(4).to_string())
if __name__=='__main__':main()
