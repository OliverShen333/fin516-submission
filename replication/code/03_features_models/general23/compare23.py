"""Paired day-block differences against frozen general_v18, at identical row IDs."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import analytic as _parity
import os,sys,time
from pathlib import Path
import numpy as np,pandas as pd
import metric_kernel as mk
from eval18 import OUT,VAL,COMB,groups,daily,values
OLD=OUT.parent/'wf_v18_unified'
def main(k):
    h,a,s,m=COMB[k];key=f'h{h}_{a}_{s}';bpk=f'h{h}_{a}_bps_y'
    if m=='T2' and h==1:return
    cols=list(dict.fromkeys(['clock','day','grid5','event','z',key+'_y',key+'_'+m,key+'_'+m+'0',bpk]))
    news=[];olds=[]
    for mo in VAL:
        n=pd.read_parquet(OUT/'preds'/f'{mo}.parquet',columns=cols);o=pd.read_parquet(OLD/'preds'/f'{mo}.parquet',columns=cols)
        assert np.array_equal(n.clock,o.clock) and _parity.matches(o[key+'_y'].to_numpy(),n[key+'_y'].to_numpy())
        news.append(n);olds.append(o)
    n=pd.concat(news,ignore_index=True);o=pd.concat(olds,ignore_index=True);days=np.sort(n.day.unique());W=mk.weights(len(days),h,7);rows=[]
    for sub,axis,bin_,mask in groups(n):
        if not mask.any():continue
        arrays=[]
        for p in [n,o]:
            z=p.loc[mask];d,_=daily(z.day.to_numpy(),z[key+'_y'].to_numpy(),z[key+'_'+m].to_numpy(),z[key+'_'+m+'0'].to_numpy(),z[bpk].to_numpy(float))
            A=np.zeros((len(days),len(mk.COLS)));A[np.searchsorted(days,d.day)]=d[mk.COLS].to_numpy(float);arrays.append(A)
        point=[values(A.sum(0)) for A in arrays];bs=[values(W@A) for A in arrays]
        for j,metric in enumerate(mk.METRICS):
            lo,hi=np.nanquantile(bs[0][:,j]-bs[1][:,j],[.025,.975])
            rows.append(dict(horizon=h,leg=a,scale=s,model=m,subset=sub,axis=axis,bin=bin_,metric=metric,old=point[1][j],new=point[0][j],diff=point[0][j]-point[1][j],ci_lo=lo,ci_hi=hi,n=int(mask.sum())))
    dest=OUT/'comparison';dest.mkdir(exist_ok=True);pd.DataFrame(rows).to_csv(dest/f'{k}.csv',index=False)
    print('COMPARE',k,flush=True)
if __name__=='__main__':main(int(sys.argv[1]) if len(sys.argv)>1 else int(os.environ['SLURM_ARRAY_TASK_ID']))
