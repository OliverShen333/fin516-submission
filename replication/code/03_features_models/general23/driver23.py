"""Driver-stratified evaluation, with unchanged physical legs and period boundaries."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import os,sys
from pathlib import Path
import numpy as np,pandas as pd
from eval18 import OUT,VAL,COMB,PERIODS,groups,cell
DATA=Path(_fin_config.resolve('data', 'derived/general_dataset_v2_K5S'))
def main(k):
    h,a,s,m=COMB[k];key=f'h{h}_{a}_{s}'
    if m=='T2' and h==1:return
    cols=list(dict.fromkeys(['clock','day','grid5','event','z',key+'_y',key+'_'+m,key+'_'+m+'0',f'h{h}_{a}_bps_y']))
    frames=[]
    for mo in VAL:
        p=pd.read_parquet(OUT/'preds'/f'{mo}.parquet',columns=cols)
        f=pd.read_parquet(DATA/f'{mo}.parquet',columns=['clock','ws_push','wp_push'])
        assert np.array_equal(p.clock,f.clock)
        w=f.ws_push.clip(lower=0).to_numpy(float);v=f.wp_push.clip(lower=0).to_numpy(float);den=w+v;q=np.divide(w,den,out=np.full(len(w),np.nan),where=den>0)
        p['driver']=np.where(q>=2/3,'spot_dominant',np.where(q<=1/3,'perp_dominant','balanced'));p.loc[~np.isfinite(q),'driver']='missing'
        frames.append(p)
    p=pd.concat(frames,ignore_index=True);rows=[]
    for period,(lo,hi) in {'ALL':('2021-01-01','2026-01-01'),**PERIODS}.items():
        qp=p[(p.day>=lo)&(p.day<hi)];nd=qp.day.nunique()
        for driver in ['spot_dominant','perp_dominant','balanced','missing']:
            z=qp[qp.driver==driver]
            if not len(z):continue
            for sub,axis,bin_,mask in groups(z):
                if not mask.any():continue
                rr,_=cell(z,h,a,s,m,'period','',period,mask,sub,axis,bin_,nd)
                for r in rr:r['driver']=driver
                rows+=rr
    dest=OUT/'drivers';dest.mkdir(exist_ok=True);pd.DataFrame(rows).to_csv(dest/f'{k}.csv.gz',index=False)
    print('DRIVER',k,flush=True)
if __name__=='__main__':main(int(sys.argv[1]) if len(sys.argv)>1 else int(os.environ['SLURM_ARRAY_TASK_ID']))
