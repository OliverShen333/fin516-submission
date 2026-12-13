# Resolve every runtime root through the public package configuration.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
"""|z|=4 continuity (grid5 only) and event-vs-grid5 differences. Piecewise-linear regression of per-bin IC / quintile spread on |z| with intercept jump and slope change at 4.
Day-block bootstrap (7-day blocks, 9999 reps, seed 20261204+10h+400) over all validation days 2021-2025; bins re-estimated inside each replicate."""
import sys,os,time
import numpy as np,pandas as pd
import metric_kernel as mk
from eval18 import OUT,VAL,COMB,read,values,daily
import eval18
mk.METRICS=eval18.mk.METRICS
EDGES=np.arange(3,5.0001,.25);WID=[('w025',np.arange(3,5.0001,.25)),('w050',np.arange(3,5.0001,.5))]
EV_BINS=[('[4,4.5)',4,4.5),('[4.5,5)',4.5,5),('[5,6)',5,6),('[6,inf)',6,np.inf),('[4,6)',4,6),('[4,inf)',4,np.inf)]
def cellstats(day,y,x,l0,bp,alldays):
    d,fl=daily(day,y,x,l0,bp)
    A=np.zeros((len(alldays),len(mk.COLS)));pos=np.searchsorted(alldays,d.day.to_numpy())
    A[pos]=d[mk.COLS].to_numpy(float);return A
def boot(A,h,rep_idx=None):
    W=mk.weights(len(A),h,7);return values(W@A[:,:len(mk.COLS)+2]) if False else None
def vals_from(A,W=None):
    cols=mk.COLS
    # A columns: COLS then hy,ly ; mk.values expects layout of COLS only; top_mean_bp uses s[...,13],s[...,14] = hy,hn per COLS definition (hy,hn)
    if W is None:return values(A[:,:len(cols)].sum(0))
    return values(W@A[:,:len(cols)])
def design(centers,jump=4.0):
    c=np.asarray(centers);t=c-jump;X=np.column_stack([np.ones_like(c),t,(c>=jump).astype(float),t*(c>=jump)]);return X
def main(k):
    t0=time.perf_counter();h,a,s,m=COMB[k];key=f'h{h}_{a}_{s}';bpk=f'h{h}_{a}_bps_y'
    cols=list(dict.fromkeys(['day','grid5','event','z',key+'_y',f'{key}_{m}',f'{key}_{m}0',bpk]))
    p=pd.concat([read(mo,cols) for mo in (os.environ['V18_MONTHS'].split(',') if os.environ.get('V18_MONTHS') else VAL)],ignore_index=True);alldays=np.array(sorted(p.day.unique()));D=len(alldays)
    z=np.abs(p.z.to_numpy());grid=p.grid5.to_numpy(bool);event=p.event.to_numpy(bool)
    W=mk.weights(D,h,7)
    def S(mask):
        if not mask.any():return None
        q=p.loc[mask];return cellstats(q.day.to_numpy(),q[key+'_y'].to_numpy(),q[f'{key}_{m}'].to_numpy(),q[f'{key}_{m}0'].to_numpy(),q[bpk].to_numpy(float),alldays)
    rows=[];jr=[]
    for wname,edges in WID:
        centers=[];Ss=[];ns=[]
        for lo,hi in zip(edges[:-1],edges[1:]):
            A=S(grid&(z>=lo)&(z<hi));Ss.append(A);centers.append((lo+hi)/2);ns.append(0 if A is None else A[:,0].sum())
        ok=[i for i,A in enumerate(Ss) if A is not None]
        pt=np.array([vals_from(Ss[i]) for i in ok]);bt=np.stack([vals_from(Ss[i],W) for i in ok],axis=1)  # (REPS,bins,metrics)
        X=design(np.array(centers)[ok]);w=np.array(ns)[ok];M=np.linalg.solve(X.T@(w[:,None]*X),(X*w[:,None]).T)
        for mi,mn in [(2,'ic'),(5,'quintile_spread'),(4,'rank_ic'),(9,'top_mean_bp')]:
            b0=M@pt[:,mi];bb=bt[:,:,mi]@M.T
            for pi,pn in enumerate(['intercept_at_4_below','slope_below','jump_at_4','slope_change']):
                lo_,hi_=np.nanquantile(bb[:,pi],[.025,.975]);jr.append(dict(horizon=h,leg=a,scale=s,model=m,width=wname,metric=mn,param=pn,estimate=b0[pi],ci_lo=lo_,ci_hi=hi_,n=int(w.sum()),bins=len(ok)))
        for i,(lo,hi) in enumerate(zip(edges[:-1],edges[1:])):
            if Ss[i] is None:continue
            for mi,mn in [(2,'ic'),(5,'quintile_spread'),(9,'top_mean_bp'),(0,'r2_train'),(1,'r2_centered')]:
                lo_,hi_=np.nanquantile(bt[:,ok.index(i),mi],[.025,.975]);rows.append(dict(horizon=h,leg=a,scale=s,model=m,width=wname,bin_lo=lo,bin_hi=hi,center=(lo+hi)/2,n=int(ns[i]),metric=mn,value=pt[ok.index(i),mi],ci_lo=lo_,ci_hi=hi_))
    pd.DataFrame(jr).to_csv(OUT/'cont'/f'jump_{k}.csv',index=False);pd.DataFrame(rows).to_csv(OUT/'cont'/f'curve_{k}.csv',index=False)
    # event vs grid5 same |z| bin (paired bootstrap on the same days)
    er=[]
    for name,lo,hi in EV_BINS:
        Ag=S(grid&(z>=lo)&(z<hi));Ae=S(event&(z>=lo)&(z<hi))
        if Ag is None or Ae is None:continue
        pg=vals_from(Ag);pe=vals_from(Ae);bg=vals_from(Ag,W);be=vals_from(Ae,W)
        for mi,mn in [(2,'ic'),(5,'quintile_spread'),(9,'top_mean_bp'),(1,'r2_centered'),(7,'calib_slope')]:
            d=be[:,mi]-bg[:,mi];lo_,hi_=np.nanquantile(d,[.025,.975])
            er.append(dict(horizon=h,leg=a,scale=s,model=m,bin=name,metric=mn,grid5=pg[mi],event=pe[mi],diff=pe[mi]-pg[mi],ci_lo=lo_,ci_hi=hi_,n_grid5=int(Ag[:,0].sum()),n_event=int(Ae[:,0].sum())))
    pd.DataFrame(er).to_csv(OUT/'cont'/f'event_vs_grid_{k}.csv',index=False)
    print('CONT',k,(h,a,s,m),round(time.perf_counter()-t0,1),flush=True)
if __name__=='__main__':
    (OUT/'cont').mkdir(exist_ok=True);main(int(sys.argv[1]) if len(sys.argv)>1 else int(os.environ['SLURM_ARRAY_TASK_ID']))
