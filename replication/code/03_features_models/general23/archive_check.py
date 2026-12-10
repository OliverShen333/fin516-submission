"""Bin-wise frozen archived coefficient sensitivity, original rows only."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import numpy as np

def compare(g,y,new,arch,tm,h,scale):
    rows=[];z=abs(g.z.to_numpy());grid=g.grid5.to_numpy(bool)
    for lo,hi,label in [(0,1,'[0,1)'),(1,2,'[1,2)'),(2,3,'[2,3)'),(3,4,'[3,4)'),(4,6,'[4,6)'),(6,np.inf,'[6,inf)')]:
        mk=grid&(z>=lo)&(z<hi)
        for j,leg in enumerate(['cs','cp']):
            yy=y[mk,j];x=new[mk,j];a=arch[mk,j];den=np.square(yy-yy.mean()).sum();delta=x-a
            r2=lambda v:1-np.square(yy-v).sum()/den if den else np.nan
            ic=lambda v:np.corrcoef(v,yy)[0,1] if len(v)>1 and np.ptp(v)>0 and np.ptp(yy)>0 else np.nan
            rows.append(dict(month=tm,horizon=h,scale=scale,leg=leg,bin=label,n=int(mk.sum()),retrained_r2_centered=r2(x),archived_r2_centered=r2(a),retrained_ic=ic(x),archived_ic=ic(a),r2_diff=r2(x)-r2(a),ic_diff=ic(x)-ic(a),prediction_max_abs_diff=float(np.max(abs(delta),initial=0)),prediction_rmse=float(np.sqrt(np.mean(delta**2))),float32_different_n=int((x.astype('float32')!=a.astype('float32')).sum())))
    return rows
