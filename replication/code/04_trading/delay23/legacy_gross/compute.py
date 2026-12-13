# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
from pathlib import Path
import os, sys, json, time, math
import numpy as np
import pandas as pd

HOME=Path(_fin_config.resolve('repo',''))
RES=HOME/'results/2026-12-04_gross_vs_cost'
BASE=Path(_fin_config.resolve('data','derived'))
PRED=BASE/'signal_dataset_v1/wf_v13_main'
OUT=BASE/'gross_cost_v19'
MONTHS=[f'{y}-{m:02d}' for y in range(2021,2026) for m in range(1,13)]
SEED=20262104
THETA=[-np.inf,0,.25,.5,1,2,3,5]
COSTS=[28.,8.,11.4,3.4]
PERIODS={'P0':('2021-01-01','2022-07-08'),'P1':('2022-07-08','2023-03-22'),'P2a':('2023-03-22','2024-01-01'),'P2b':('2024-01-01','2025-01-01'),'P2c':('2025-01-01','2026-01-01')}
MANIFEST=[]
def read(p,**kw):
    p=Path(p)
    assert not any(x.startswith('2026-') for x in p.parts),p
    assert not p.name.startswith('2026-'),p
    MANIFEST.append(str(p))
    return pd.read_parquet(p,**kw)
def dump(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x') as f:json.dump(x,f,indent=2,default=lambda v:v.item() if isinstance(v,np.generic) else str(v))
def csv(df,p):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x') as f:df.to_csv(f,index=False)
def month(k,pilot=False):
    t0=time.perf_counter();mo=MONTHS[k];assert '2021-01'<=mo<='2025-12'
    tag=('pilot_' if pilot else '')+mo
    dest=OUT/'monthly'/f'{tag}.parquet';dest.parent.mkdir(parents=True,exist_ok=True);assert not dest.exists()
    rp=PRED/'checks'/f'resolved_{mo}.json'
    pt=json.loads(rp.read_text())['tag'] if rp.exists() else mo
    pred=[]
    for h in [1,5]:
        cols=['event_id','month','day','start','sign','driver','D','Y_cs_bps_actual','Y_cp_bps_actual']+[f'Y_{leg}_bps__frozen__{m}' for m in ['M0','M6'] for leg in ['cs','cp']]
        p=read(PRED/'tasks'/f'{pt}_h{h}.parquet',columns=cols)
        assert p.event_id.is_unique and (p.month==mo).all()
        pred.append(p)
    assert pred[0].event_id.tolist()==pred[1].event_id.tolist()
    f=read(BASE/'stage2_rms_full_v1/features'/f'{mo}.parquet',columns=['clock','spot','perp'])
    if k+1<len(MONTHS):
        nxt=MONTHS[k+1];nf=read(BASE/'stage2_rms_full_v1/features'/f'{nxt}.parquet',columns=['clock','spot','perp'],filters=[('clock','<=',int(f.clock.iloc[-1])+10)])
        f=pd.concat([f,nf],ignore_index=True)
    clock=f.clock.to_numpy();prices=f[['spot','perp']].to_numpy();assert (np.diff(clock)==1).all()
    ix=np.searchsorted(clock,pred[0].start.to_numpy());assert np.array_equal(clock[ix],pred[0].start)
    valid=np.isfinite(prices)&(prices>0)
    last=np.maximum.accumulate(np.where(valid,np.arange(len(clock))[:,None],-1),axis=0)
    assert (last<=np.arange(len(clock))[:,None]).all()
    qq=[];rows=[];examples=[]
    for h,p in zip([1,5],pred):
        q=p[['event_id','month','day','start','sign','driver','D']].copy()
        q['h']=h;q['g_target']=p.Y_cs_bps_actual.to_numpy(float)+p.Y_cp_bps_actual.to_numpy(float)
        for m in ['M0','M6']:
            q['x_'+m]=p[f'Y_cs_bps__frozen__{m}'].to_numpy(float)+p[f'Y_cp_bps__frozen__{m}'].to_numpy(float)
            # Independent scalar addition, no rounding or serialization conversion.
            err=max(abs(float(p.iloc[j][f'Y_cs_bps__frozen__{m}'])+float(p.iloc[j][f'Y_cp_bps__frozen__{m}'])-q.iloc[j]['x_'+m]) for j in range(min(50,len(p))))
            assert err<1e-9
            qq.append({'check':'prediction_sum','h':h,'model':m,'max_abs_error':err,'pass':err<1e-9})
        for L in [0,1,2,5]:
            en=ix+L;ex=en+h;inside=(en<len(clock))&(ex<len(clock))
            se=en.clip(0,len(clock)-1);sx=ex.clip(0,len(clock)-1)
            ok=inside&valid[se].all(1)
            source=last[sx];ok &= (source>=se[:,None]).all(1)
            ent=prices[se];end=prices[source.clip(0),np.arange(2)]
            assert (clock[se[inside]]==p.start.to_numpy()[inside]+L).all(),'entry exact second only'
            assert (source[ok]>=en[ok,None]).all() and (source[ok]<=ex[ok,None]).all()
            r=(end-ent)/ent;sg=p.sign.to_numpy()
            gross=sg*(r[:,0]-r[:,1])*1e4;gross[~ok]=np.nan
            log=sg*(np.log(end[:,0])*1e4-np.log(ent[:,0])*1e4-np.log(end[:,1])*1e4+np.log(ent[:,1])*1e4)
            q[f'g_L{L}']=gross;q[f'no_entry_L{L}']=inside&~valid[se].all(1);q[f'boundary_L{L}']=~inside
            if L==0:
                a=q.g_target.to_numpy();err=float(np.max(abs(gross-a)))
                # Reconstruct old target in exactly the old order of operations.
                lp=np.log(prices)*1e4
                log_old=sg*((lp[source[:,0],0]-lp[en,0])-(lp[source[:,1],1]-lp[en,1]))
                logerr=float(np.max(abs(log_old-a)))
                conversion=sg*((r[:,0]-np.log1p(r[:,0]))-(r[:,1]-np.log1p(r[:,1])))*1e4
                residual=float(np.max(abs(gross-a-conversion)))
                qq += [{'check':'L0_simple_vs_target_original_tolerance','h':h,'max_abs_error':err,'pass':err<1e-9},{'check':'L0_log_vs_target','h':h,'max_abs_error':logerr,'pass':logerr<1e-9},{'check':'simple_log_conversion_residual','h':h,'max_abs_error':residual,'pass':residual<1e-9}]
            # Real event examples, including both signs, for independently repeating VWAP lookup.
            for sign in [-1,1]:
                ids=np.flatnonzero(ok&(sg==sign))
                if len(ids):
                    j=int(ids[0]);na=[]
                    for leg in range(2):
                        z=int(ex[j])
                        while z>=en[j] and not valid[z,leg]:z-=1
                        na.append(float(prices[z,leg]))
                    naive=int(sg[j])*((na[0]-float(ent[j,0]))/float(ent[j,0])-(na[1]-float(ent[j,1]))/float(ent[j,1]))*1e4
                    assert abs(naive-gross[j])<1e-9
                    examples.append(dict(month=mo,h=h,L=L,sign=int(sign),event_id=q.event_id.iloc[j],entry_second=int(clock[en[j]]),exit_endpoint=int(clock[ex[j]]),spot_exit_source=int(clock[source[j,0]]),perp_exit_source=int(clock[source[j,1]]),spot_entry=ent[j,0],perp_entry=ent[j,1],spot_exit=na[0],perp_exit=na[1],g_vector=gross[j],g_naive=naive,error=abs(naive-gross[j])))
        rows.append(q)
    allq=pd.concat(rows,ignore_index=True);allq.to_parquet(dest,index=False,compression='zstd')
    dump(RES/'checks'/f'{tag}.json',{'month':mo,'qc':qq,'n_per_h':len(p),'causal_pass':True,'input_paths':MANIFEST,'wall_s':time.perf_counter()-t0,'output_bytes':dest.stat().st_size})
    csv(pd.DataFrame(examples),RES/'checks'/f'{tag}_examples.csv')
    print(tag,len(allq),time.perf_counter()-t0,flush=True)

def bootstrap(daily,reps=9999):
    # Columns: per-threshold n, sum(g), positive, above four costs.
    nd=len(daily);b=min(7,nd);nb=math.ceil(nd/b);rem=nd-(nb-1)*b
    if nd==0:return np.full((2,daily.shape[1]),np.nan)
    rng=np.random.default_rng(SEED);prefix=np.vstack([np.zeros((1,daily.shape[1])),daily.cumsum(0)])
    full=prefix[b:]-prefix[:-b];tail=prefix[rem:]-prefix[:-rem]
    sims=np.empty((reps,daily.shape[1]))
    for a in range(0,reps,128):
        z=min(128,reps-a);starts=rng.integers(0,nd-b+1,size=(z,nb))
        sims[a:a+z]=full[starts[:,:-1]].sum(1)+tail[starts[:,-1]]
    sims=sims.reshape(reps,len(THETA),7)
    with np.errstate(divide='ignore',invalid='ignore'):
        estimates=sims[:,:,1:]/sims[:,:,:1]
    return np.nanquantile(estimates,[.025,.975],axis=0), np.isfinite(estimates[:,:,0]).sum(0)

def groups(df):
    yield 'all','all',np.ones(len(df),bool)
    for y in range(2021,2026):yield 'year',str(y),df.month.str.startswith(str(y)).to_numpy()
    day=df.day.astype(str).to_numpy()
    for p,(a,b) in PERIODS.items():yield 'period',p,(day>=a)&(day<b)
    ts=df.start.to_numpy()
    windows=[('early_conditional','2021-01-01','2021-12-21 06:00'),('pre_zero_documented','2021-12-21 06:00','2022-07-08 14:00'),('zero_fee','2022-07-08 14:00','2023-03-22'),('post_zero_documented','2023-03-22','2023-06-01'),('later_unknown','2023-06-01','2026-01-01')]
    for lab,a,b in windows:
        aa=int(pd.Timestamp(a,tz='UTC').timestamp());bb=int(pd.Timestamp(b,tz='UTC').timestamp())
        yield 'fee_segment',lab,(ts>=aa)&(ts<bb)
    D=df.D.to_numpy()
    for lab,a,b in [('<0.5',0,.5),('0.5-1',.5,1),('1-2',1,2),('>=2',2,np.inf)]:yield 'D',lab,(D>=a)&(D<b)
    for dr in ['spot_dominant','perp_dominant','balanced']:yield 'driver',dr,(df.driver==dr).to_numpy()

def aggregate(k,pilot=False):
    t0=time.perf_counter();h=[1,5][k//10];m=['M0','M6'][(k//5)%2];measure=['target','L0','L1','L2','L5'][k%5]
    tag=('pilot_' if pilot else '')+f'h{h}_{m}_{measure}'
    paths=[OUT/'monthly'/f'{"pilot_" if pilot else ""}{mo}.parquet' for mo in (MONTHS[:1] if pilot else MONTHS)]
    df=pd.concat([read(p) for p in paths],ignore_index=True);df=df[df.h==h].reset_index(drop=True)
    col='g_'+measure;summary=[];cost=[];independent=[]
    for kind,label,mask in groups(df):
        d=df[mask].copy();base_n=len(d)
        if not base_n:continue
        days=sorted(d.day.astype(str).unique());nd=len(days)
        di=pd.Categorical(d.day.astype(str),categories=days).codes
        g=d[col].to_numpy(float);x=d['x_'+m].to_numpy();ok=np.isfinite(g)
        daily=np.zeros((nd,len(THETA),7));raw=[]
        for j,th in enumerate(THETA):
            selected=x>=th;z=selected&ok;v=g[z];n=len(v)
            daily[:,j,0]=np.bincount(di[z],minlength=nd)
            daily[:,j,1]=np.bincount(di[z],weights=v,minlength=nd)
            daily[:,j,2]=np.bincount(di[z],weights=(v>0),minlength=nd)
            for ci,c in enumerate(COSTS):daily[:,j,3+ci]=np.bincount(di[z],weights=(v>c),minlength=nd)
            raw.append((selected,z,v,n))
        ci,valid_reps=bootstrap(daily.reshape(nd,-1))
        for j,th in enumerate(THETA):
            selected,z,v,n=raw[j];mean=float(v.mean()) if n else np.nan
            fields=dict(h=h,model=m,measure=measure,group_type=kind,group=label,theta='all' if j==0 else str(th),theta_bp=th,n=n,n_selected=int(selected.sum()),n_group=base_n,n_days=nd,events_per_day=n/nd,share_events=n/base_n,share_selected=float(selected.mean()),mean_g=mean,median_g=float(np.median(v)) if n else np.nan,positive_share=float(np.mean(v>0)) if n else np.nan,mean_ci_lo=ci[0,j,0],mean_ci_hi=ci[1,j,0],breakeven_per_fill_bp=mean/4,unavailable_share=float(np.mean(~ok[selected])) if selected.any() else np.nan,block_days=min(7,nd),bootstrap_reps=9999,bootstrap_valid_reps=int(valid_reps[j]),bootstrap_seed=SEED)
            if measure!='target':
                fields['no_entry_share']=float(d.loc[selected,f'no_entry_{measure}'].mean()) if selected.any() else np.nan
                fields['boundary_share']=float(d.loc[selected,f'boundary_{measure}'].mean()) if selected.any() else np.nan
            summary.append(fields)
            for ii,c in enumerate(COSTS):cost.append({**fields,'cost_bp':c,'above_cost_share':float(np.mean(v>c)) if n else np.nan,'above_cost_ci_lo':ci[0,j,ii+2],'above_cost_ci_hi':ci[1,j,ii+2],'mean_exceeds_cost_n1000':bool(n>=1000 and mean>c)})
            if kind=='all' and j in [0,3]:
                values=[float(gg) for gg,xx in zip(g,x) if np.isfinite(gg) and xx>=th]
                naive=math.fsum(values)/len(values) if values else np.nan
                err=abs(naive-mean) if values else 0
                independent.append({'h':h,'model':m,'measure':measure,'theta':fields['theta'],'n':n,'naive_mean':naive,'vector_mean':mean,'error':err,'pass':err<1e-9})
    csv(pd.DataFrame(summary),RES/'tables/parts'/f'{tag}_summary.csv');csv(pd.DataFrame(cost),RES/'tables/parts'/f'{tag}_cost.csv')
    dump(RES/'checks'/f'{tag}_aggregate.json',{'independent':independent,'wall_s':time.perf_counter()-t0,'input_paths':MANIFEST})
    print(tag,len(summary),time.perf_counter()-t0,flush=True)

if __name__=='__main__':
    mode=sys.argv[1];k=int(sys.argv[2]) if len(sys.argv)>2 else int(os.environ.get('SLURM_ARRAY_TASK_ID','0'))
    if mode in ['month','pilot']:month(k,mode=='pilot')
    elif mode in ['aggregate','pilot_aggregate']:aggregate(k,mode=='pilot_aggregate')
