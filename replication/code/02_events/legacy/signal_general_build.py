"""General (all-seconds) signal table, Part B of protocol signal_wf_v3. Array task k -> DEV_MONTHS[k] (2020-01..2025-12).
Rows: every 5th calendar second (clock%5==0) with RMS2 eligibility and both-market VWAP ('grid5'), plus every RMS2 event trigger second ('event').
All state variables use information up to and including the second t only."""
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
from signal_io import load_dev,DEV_MONTHS
R=Path(_fin_config.resolve('data', ''));D=R/'derived';O=D/'stage2_rms_full_v1';PR=D/'all_months_v1/prices';OUT=D/'general_dataset_v1';OUT.mkdir(parents=True,exist_ok=True)
H=[1,5,10,30,60];EPS=1e-10;PAD=3600
k=int(sys.argv[1]) if len(sys.argv)>1 else int(os.environ['SLURM_ARRAY_TASK_ID']);mo=DEV_MONTHS[k]
def rd(path,cols):return pd.read_parquet(path,columns=cols)
FC=['clock','spot','perp','basis','mu','sigma2','eligible2','reset']
f=rd(O/'features'/f'{mo}.parquet',FC);n=len(f)
qs={mk:rd(PR/mo/f'{mk}.parquet',['quantity','buy_quantity']) for mk in ['spot','perp']}
pad=0
if k:
    pf=rd(O/'features'/f'{DEV_MONTHS[k-1]}.parquet',FC).tail(PAD);pad=len(pf);f=pd.concat([pf,f],ignore_index=True)
    for mk in qs:qs[mk]=pd.concat([rd(PR/DEV_MONTHS[k-1]/f'{mk}.parquet',['quantity','buy_quantity']).tail(PAD),qs[mk]],ignore_index=True)
nxt=0
if k+1<len(DEV_MONTHS):
    nf=rd(O/'features'/f'{DEV_MONTHS[k+1]}.parquet',FC).head(60);nxt=len(nf);f=pd.concat([f,nf],ignore_index=True)
    for mk in qs:qs[mk]=pd.concat([qs[mk],rd(PR/DEV_MONTHS[k+1]/f'{mk}.parquet',['quantity','buy_quantity']).head(60)],ignore_index=True)
clock=f.clock.to_numpy();N=len(f);b=f.basis.to_numpy();mu=f.mu.to_numpy();sg=f.sigma2.to_numpy();el=f.eligible2.to_numpy(bool);rs=f.reset.to_numpy(bool)
S=f.spot.to_numpy();Pp=f.perp.to_numpy();lS=np.log(S);lP=np.log(Pp);vS=np.isfinite(lS);vP=np.isfinite(lP)
idx_all=np.arange(N);inmonth=(idx_all>=pad)&(idx_all<pad+n)
grid5=inmonth&(clock%5==0)&el&vS&vP&(sg>EPS)
ev=load_dev(['event_id','start'],months=[mo]);eix=np.searchsorted(clock,ev.start.to_numpy());assert np.array_equal(clock[eix],ev.start.to_numpy())
isev=np.zeros(N,bool);isev[eix]=True
sel=np.flatnonzero(grid5|isev);ix=sel
out=pd.DataFrame({'clock':clock[ix],'month':mo,'grid5':grid5[ix],'event':isev[ix]})
d_=b[ix]-mu[ix];out['b']=b[ix];out['mu']=mu[ix];out['sigma']=sg[ix];out['d']=d_;out['z']=d_/sg[ix];out['sign']=np.where(d_>0,1,-1).astype(np.int8)
sign=out.sign.to_numpy().astype(float)
# lags and future returns (bps, raw) for each horizon
for h in H:
    pos=ix[:,None]+np.arange(-5,2)[None,:]*h;ins=(pos>=0)&(pos<N);sf=pos.clip(0,N-1);vals=np.stack([lS[sf],lP[sf]],axis=2)*1e4;val=np.isfinite(vals).all(2)&ins
    r=np.diff(vals,axis=1);rv=val[:,1:]&val[:,:-1]
    for lag in range(1,6):
        out[f's{lag}_h{h}']=np.where(rv[:,5-lag],r[:,5-lag,0],np.nan).astype(np.float32);out[f'p{lag}_h{h}']=np.where(rv[:,5-lag],r[:,5-lag,1],np.nan).astype(np.float32)
    out[f'ys_h{h}']=np.where(rv[:,5],r[:,5,0],np.nan).astype(np.float32);out[f'yp_h{h}']=np.where(rv[:,5],r[:,5,1],np.nan).astype(np.float32)
    out[f'hist_ok_h{h}']=rv[:,:5].all(1);out[f'fut_ok_h{h}']=rv[:,5]
# pre-120s state (rows ix-120..ix-1, strictly before t)
def csum(a):return np.r_[0.,np.cumsum(np.nan_to_num(a,nan=0.))]
def roll(c,i):return c[i]-c[np.maximum(0,i-120)]
cnt=np.minimum(np.maximum(ix-0,0),120).astype(float);cnt=np.where(ix>=120,120,ix).astype(float)
ret=[]
for lp,v in [(lS,vS),(lP,vP)]:
    r=np.r_[np.nan,1e4*np.diff(lp)];r[~np.r_[False,np.diff(clock)==1]]=np.nan;ret.append(r)
rv2=.5*(ret[0]**2+ret[1]**2);rvok=np.isfinite(rv2);rn=roll(csum(rvok.astype(float)),ix);out['pre_vol_bps']=np.where(rn>=20,np.sqrt(roll(csum(rv2),ix)/np.maximum(rn,1)),np.nan)
paired=vS&vP;out['pair_active']=100*roll(csum(paired.astype(float)),ix)/cnt
for mk,lp,v in [('spot',lS,vS),('perp',lP,vP)]:
    q=qs[mk].quantity.to_numpy();bq=qs[mk].buy_quantity.to_numpy();px=np.exp(lp);quote=np.where(v,q*px,0.)
    qq=roll(csum(q),ix);bb=roll(csum(bq),ix);out[f'pre_{mk}_quote_per_second']=roll(csum(quote),ix)/cnt;out[f'pre_{mk}_imbalance']=np.divide(2*bb-qq,qq,out=np.full(len(ix),np.nan),where=qq>0)
# formation analogue: last normal-band point strictly before t, within the current no-reset segment
normal=el&(np.abs(b-mu)<=2*sg);prev=np.r_[-1,np.maximum.accumulate(np.where(normal,idx_all,-1))[:-1]];lastreset=np.maximum.accumulate(np.where(rs,idx_all,-1))
a=prev[ix];has=(a>=0)&(a>=lastreset[ix]);sa=np.maximum(a,0)
out['since_anchor_s']=np.where(has,clock[ix]-clock[sa],np.nan)
out['ws_push']=np.where(has,-sign*1e4*(lS[ix]-lS[sa]),np.nan);out['wp_push']=np.where(has,sign*1e4*(lP[ix]-lP[sa]),np.nan);out['wm_push']=np.where(has,-sign*(mu[ix]-mu[sa]),np.nan)
# event state: an RMS2 event opened strictly before t and not yet repaired
fe=pd.read_parquet(D/'stage3_formation_v1/formation_rms2.parquet',columns=['start','end']).sort_values('start');st=fe.start.to_numpy();en=fe.end.to_numpy()
pos=np.searchsorted(st,clock[ix],side='left')-1;okp=pos>=0;pp=np.maximum(pos,0);act=okp&(clock[ix]<en[pp]);out['active_event']=act;out['since_trigger_s']=np.where(act,clock[ix]-st[pp],np.nan)
# funding (settled rate with 60 s guard, as events)
fd=pd.read_parquet(D/'stage3_funding_v1/funding.parquet',columns=['calc_time','funding_bps']);ft=fd.calc_time.to_numpy();t=clock[ix].astype(float)*1000
ii=np.searchsorted(ft+60000,t,side='right')-1;valid=ii>=0;safe=np.maximum(ii,0);age=(t-ft[safe])/1000;valid&=(age<=28860)
out['funding_valid']=valid;out['funding_bps']=np.where(valid,fd.funding_bps.to_numpy()[safe],np.nan);out['to_settlement_s']=((np.floor(t/28800000)+1)*28800000-t)/1000
# month label by start-1 (events table convention) and day
out['day']=pd.to_datetime(out.clock-1,unit='s',utc=True).dt.strftime('%Y-%m-%d')
ev_ids=dict(zip(ev.start.to_numpy(),ev.event_id.to_numpy()));out['event_id']=out.clock.map(ev_ids)
_atomic_frame(out,'to_parquet',OUT/f'{mo}.parquet', index=False)
print('GENERAL',mo,len(out),int(out.grid5.sum()),int(out.event.sum()),flush=True)
