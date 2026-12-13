"""Per-month lag/target columns for horizons 1,5,10,30,60 s that keep events with missing history points.
Outputs lags_v3/<month>.parquet (event_id, s1..s5,p1..p5,ys,yp, hist_ok, fut_ok per horizon).
QC: for events that satisfied the v2 seven-endpoint rule the values equal the stored table; the rule itself is reproduced exactly."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
_fin_sys.path.insert(0, str(_fin_package / "code/01_data"))
from stage_io import frame as _atomic_frame, text as _atomic_text
import os,sys,json,numpy as np,pandas as pd
from pathlib import Path
from signal_io import load_dev,DEV_MONTHS,ROOT
R=Path(_fin_config.resolve('data', ''));O=R/'derived/stage2_rms_full_v1';OUT=ROOT/'lags_v3';OUT.mkdir(parents=True,exist_ok=True)
H=[1,5,10,30,60]
k=int(sys.argv[1]) if len(sys.argv)>1 else int(os.environ['SLURM_ARRAY_TASK_ID']);mo=DEV_MONTHS[k]
ev=load_dev(None,months=[mo]);cols=['clock','spot','perp']
d=pd.read_parquet(O/'features'/f'{mo}.parquet',columns=cols)
if k:d=pd.concat([pd.read_parquet(O/'features'/f'{DEV_MONTHS[k-1]}.parquet',columns=cols).tail(300),d],ignore_index=True)
if k+1<len(DEV_MONTHS):d=pd.concat([d,pd.read_parquet(O/'features'/f'{DEV_MONTHS[k+1]}.parquet',columns=cols).head(60)],ignore_index=True)
clock=d.clock.to_numpy();lp=np.log(d[['spot','perp']].to_numpy())*1e4
ix=np.searchsorted(clock,ev.start.to_numpy());assert np.array_equal(clock[ix],ev.start.to_numpy())
out=pd.DataFrame({'event_id':ev.event_id.to_numpy()});qc={}
for h in H:
    pos=ix[:,None]+np.arange(-5,2)[None,:]*h;inside=(pos>=0)&(pos<len(clock));safe=pos.clip(0,len(clock)-1);vals=lp[safe];valid=np.isfinite(vals).all(2)&inside
    r=np.diff(vals,axis=1);rv=valid[:,1:]&valid[:,:-1]
    for lag in range(1,6):
        out[f's{lag}_h{h}']=np.where(rv[:,5-lag],r[:,5-lag,0],np.nan);out[f'p{lag}_h{h}']=np.where(rv[:,5-lag],r[:,5-lag,1],np.nan)
    out[f'ys_h{h}']=np.where(rv[:,5],r[:,5,0],np.nan);out[f'yp_h{h}']=np.where(rv[:,5],r[:,5,1],np.nan)
    out[f'hist_ok_h{h}']=rv[:,:5].all(1);out[f'fut_ok_h{h}']=rv[:,5]
    # reproduce the stored v2 seven-endpoint rule
    strict=out[f'hist_ok_h{h}']&out[f'fut_ok_h{h}'];stored=ev[f'valid_h{h}'].to_numpy(bool)
    assert np.array_equal(strict.to_numpy(),stored),(mo,h,int(strict.sum()),int(stored.sum()))
    for c in [f's{l}_h{h}' for l in range(1,6)]+[f'p{l}_h{h}' for l in range(1,6)]+[f'ys_h{h}',f'yp_h{h}']:
        a=out[c].to_numpy()[stored];b=ev[c].to_numpy()[stored];assert np.allclose(a,b,atol=1e-8),(mo,h,c)
    qc[h]=dict(events=len(out),strict=int(strict.sum()),fut_ok=int(out[f'fut_ok_h{h}'].sum()),hist_ok=int(out[f'hist_ok_h{h}'].sum()))
_atomic_frame(out,'to_parquet',OUT/f'{mo}.parquet', index=False);print('LAGS',mo,qc,flush=True)
