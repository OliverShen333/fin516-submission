"""Independent checks using the full first validation month."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import os,json
from pathlib import Path
import numpy as np,pandas as pd
from eval18 import OUT,month
def main():
    month(0)
    mo='2021-01';p=pd.read_parquet(OUT/'preds'/f'{mo}.parquet');tab=pd.read_csv(OUT/'metrics/monthly'/f'{mo}.csv');rows=[]
    for model in ['T1','T3']:
        for leg,scale,sub,lo,hi,lab in [('cs','bps','grid5',4,6,'[4,6)'),('cp','bps','event',6,np.inf,'[6,inf)')]:
            mask=p[sub].to_numpy(bool)&(p.z.abs().to_numpy()>=lo)&(p.z.abs().to_numpy()<hi)
            key=f'h5_{leg}_{scale}';x=p.loc[mask,key+'_'+model].to_numpy(float);y=p.loc[mask,key+'_y'].to_numpy(float)
            ic=np.corrcoef(x,y)[0,1];r2=1-np.sum((x-y)**2)/np.sum((y-y.mean())**2)
            z=tab[(tab.model==model)&(tab.leg==leg)&(tab.scale==scale)&(tab.horizon==5)&(tab.subset==sub)&(tab.axis=='zc')&(tab.bin==lab)]
            di=abs(ic-float(z[z.metric=='ic'].value.iloc[0]));dr=abs(r2-float(z[z.metric=='r2_centered'].value.iloc[0]))
            rows.append(dict(model=model,leg=leg,scale=scale,subset=sub,bin=lab,n=len(x),ic=ic,r2=r2,ic_error=di,r2_error=dr,passed=max(di,dr)<1e-9))
    pd.DataFrame(rows).to_csv(OUT/'checks/independent_cells.csv',index=False)
    assert all(r['passed'] for r in rows),rows
    for f in [OUT/'checks'/f'{mo}_lstsq.json',OUT/'checks'/f'{mo}_v18_parity.json']:
        d=json.loads(f.read_text());assert d['passed'],d
    from eval18 import period
    from cont18 import main as continuity
    (OUT/'cont').mkdir(exist_ok=True)
    period(35)
    continuity(35)
    print('PILOT_CHECK_PASS',rows,flush=True)
if __name__=='__main__':main()
