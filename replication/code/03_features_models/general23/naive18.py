"""Independent naive recomputation of IC and centered R2 for two cells (plain numpy, no metric_kernel)."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import os,json,sys,numpy as np,pandas as pd
from pathlib import Path
B=Path(_fin_config.resolve('data', 'derived/signal_dataset_v1'))/os.environ.get('V18_DIR','wf_v23_general23');MO=os.environ.get('NAIVE_MONTH','2023-05');PE=os.environ.get('NAIVE_PERIOD','P2a')
RES=Path(_fin_config.resolve('repo', 'results/2026-12-05_general23'))
CELLS=[dict(month=MO,period=PE,h=5,leg='cs',scale='bps',model='L1',subset='grid5',axis='zc',bin='[4,6)'),
       dict(month=MO,period=PE,h=5,leg='cp',scale='norm',model='T1',subset='event',axis='zc',bin='[6,inf)')]
def main():
    mt=pd.read_csv(B/f'metrics/monthly/{MO}.csv');out=[]
    p=pd.read_parquet(B/f'preds/{MO}.parquet')
    for c in CELLS:
        key=f"h{c['h']}_{c['leg']}_{c['scale']}";z=np.abs(p.z.to_numpy())
        lo,hi={'[4,6)':(4,6),'[6,inf)':(6,np.inf)}[c['bin']];m=(p[c['subset']].to_numpy(bool))&(z>=lo)&(z<hi)
        y=p.loc[m,key+'_y'].to_numpy(float);x=p.loc[m,f"{key}_{c['model']}"].to_numpy(float)
        ic=np.corrcoef(x,y)[0,1];r2=1-np.sum((y-x)**2)/np.sum((y-y.mean())**2)
        sel=mt[(mt.period==c['period'])&(mt.horizon==c['h'])&(mt.leg==c['leg'])&(mt.scale==c['scale'])&(mt.model==c['model'])&(mt.subset==c['subset'])&(mt.axis==c['axis'])&(mt.bin==c['bin'])]
        vi=float(sel[sel.metric=='ic'].value.iloc[0]);vr=float(sel[sel.metric=='r2_centered'].value.iloc[0])
        out.append(dict(**c,n=int(m.sum()),naive_ic=ic,table_ic=vi,abs_diff_ic=abs(ic-vi),naive_r2=r2,table_r2=vr,abs_diff_r2=abs(r2-vr)))
    df=pd.DataFrame(out);df.to_csv(RES/('tables/independent_cells.csv' if 'pilot' not in str(B) else 'tables/pilot_independent_cells.csv'),index=False);print(df.T.to_string())
if __name__=='__main__':main()
