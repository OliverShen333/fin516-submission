"""Reuse frozen B1 predictions; all numerical work runs in Slurm."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import os, sys, json, hashlib, resource, time, subprocess
from pathlib import Path
import numpy as np
import pandas as pd
sys.dont_write_bytecode=True
BASE=Path(_fin_config.resolve('repo', ''))
sys.path.insert(0,str(BASE/'code/lead_d_base'))
import compute as upstream
OUT=BASE/'results/2026-12-08_p2_spotled'
SEED=20261556; REPS=9999
PERIODS={k:upstream.PERIODS[k] for k in ['P1','P2','P3','P3a','2026']}
def homecheck():
    used=int(subprocess.check_output(['du','-sx',_fin_config.resolve('user', '')],text=True).split()[0])*1024
    assert used<=9*1024**3, f'Home exceeds 9 GiB: {used}'
    return used
def save(rows,name):
    p=OUT/'tables'/f'{name}.csv'; assert not p.exists(),p
    pd.DataFrame(rows).to_csv(p,index=False,float_format='%.17g')
def moments(d):
    a=[]
    for leg in ['spot','perp']:
        y=d[leg+'_actual'].to_numpy(float); b=d['B1_'+leg+'_base'].to_numpy(float); f=d['B1_'+leg+'_full'].to_numpy(float)
        a.extend([np.ones(len(y)),y,y*y,b,b*b,b*y,f,f*f,f*y])
    return np.column_stack(a)
DRAW_KEY=0
def draws(n):
    rng=np.random.default_rng(np.random.SeedSequence(SEED,spawn_key=(DRAW_KEY,))); b=min(7,n); nb=(n+b-1)//b
    for k in range(0,REPS,128):
        s=rng.integers(0,n-b+1,(min(128,REPS-k),nb))
        yield (s[:,:,None]+np.arange(b)).reshape(len(s),-1)[:,:n]
def daily_cells(d,labels,ncells):
    days,ix=np.unique(d.day.astype(str),return_inverse=True)
    m=moments(d); flat=ix*ncells+np.asarray(labels)
    a=np.column_stack([np.bincount(flat,weights=m[:,j],minlength=len(days)*ncells) for j in range(18)]).reshape(len(days),ncells,18)
    return days,a
def eval_cells(d,labels,ncells):
    days,a=daily_cells(d,labels,ncells)
    point=a.sum(0); boot=np.concatenate([a[ix].sum(1) for ix in draws(len(days))])
    return point,boot
def metrics(s):
    v=upstream.values(s)
    return np.concatenate([v,(v[...,2]-v[...,5])[...,None]],axis=-1)
NAMES=['spot_base_ic','spot_full_ic','spot_gain','perp_base_ic','perp_full_ic','perp_gain','difference']
def record(meta,point,boot,n):
    v=metrics(point); bs=metrics(boot); ci=np.nanquantile(bs,[.025,.975],axis=0)
    r=dict(meta,n=int(n),seed=SEED,reps=REPS)
    for j,name in enumerate(NAMES):
        r[name]=v[j];r[name+'_lo']=ci[0,j];r[name+'_hi']=ci[1,j]
    return r,bs
def contrast(meta,p,b):
    ci=np.nanquantile(b,[.025,.975],axis=0);r=dict(meta,seed=SEED,reps=REPS)
    for j,name in enumerate(NAMES):r[name]=p[j];r[name+'_lo']=ci[0,j];r[name+'_hi']=ci[1,j]
    return r
def main():
    global DRAW_KEY
    assert os.environ.get('SLURM_JOB_ID');start=time.time();hb=homecheck()
    manifest=[];frames=[]
    for mo in upstream.MONTHS:
        pp=upstream.OUT/'predictions'/f'{mo}_spot_dominant.parquet';ep=upstream.eventpath(mo)
        p=pd.read_parquet(pp,columns=['event_id','day','spot_actual','perp_actual']+['B1_'+l+'_'+m for l in ['spot','perp'] for m in ['base','full']])
        e=pd.read_parquet(ep,columns=['event_id','start','driver','D','sigma0','q','spot_push_bps','perp_push_bps'])
        z=p.merge(e,on='event_id',how='left',validate='one_to_one',indicator=True)
        assert z._merge.eq('both').all() and z.driver.eq('spot_dominant').all()
        frames.append(z.drop(columns=['_merge','driver']))
        for path in [pp,ep]:manifest.append(dict(path=str(path),bytes=path.stat().st_size,mtime_ns=path.stat().st_mtime_ns))
    data=pd.concat(frames,ignore_index=True);del frames
    assert data.event_id.is_unique and np.isfinite(data.drop(columns=['event_id','day']).to_numpy(float)).all()
    data=data.sort_values('start').reset_index(drop=True)
    data['gap_spotled_seconds']=data.start.diff()
    data['hour_utc']=(data.start//3600%24).astype(int)
    data['perp_to_spot_push']=data.perp_push_bps/data.spot_push_bps
    pool=data[data.day.lt(PERIODS['P2'][1])]
    cuts={n:np.quantile(pool.D,np.arange(1,n)/n) for n in [4,10]}
    save([dict(scheme=f'pooled_P1_P2_D_{n}',cut=i+1,value=x) for n,c in cuts.items() for i,x in enumerate(c)],'cutpoints')
    level=[];dist=[];hours=[];strata=[];monthly=[];trim=[];rec=[];periodstats={};periodbs={};cells={};pdata={};stratacells={}
    for pi,(period,(lo,hi)) in enumerate(PERIODS.items()):
        DRAW_KEY=pi
        d=data[data.day.ge(lo)&data.day.lt(hi)].copy();pdata[period]=d
        p,b=eval_cells(d,np.zeros(len(d),int),1);p=p[0];b=b[:,0]
        row,bs=record(dict(period=period,n_days=d.day.nunique()),p,b,len(d));level.append(row);periodstats[period]=metrics(p);periodbs[period]=bs
        print(period,len(d),'difference',row['difference'],flush=True)
        for col in ['D','sigma0','q','perp_to_spot_push','gap_spotled_seconds']:
            x=d[col].to_numpy();x=x[np.isfinite(x)]
            for prob,val in zip([0,.05,.25,.5,.75,.95,1],np.quantile(x,[0,.05,.25,.5,.75,.95,1])):
                dist.append(dict(period=period,variable=col,quantile=prob,value=val,n_valid=len(x),n_total=len(d)))
        for h in range(24):hours.append(dict(period=period,hour_utc=h,n=int(d.hour_utc.eq(h).sum()),share=d.hour_utc.eq(h).mean()))
        for scheme,c in [('D_quartile',cuts[4]),('q_interval',np.array([.75,.85,.95,1.]))]:
            lab=np.searchsorted(c,d['D' if scheme=='D_quartile' else 'q'].to_numpy(),side='left');pc,bc=eval_cells(d,lab,len(c)+1)
            stratacells[period,scheme]=(pc,bc)
            for j in range(len(c)+1):
                if (lab==j).sum()==0:continue
                r,_=record(dict(period=period,scheme=scheme,bin=j+1,lower=-np.inf if j==0 else c[j-1],upper=np.inf if j==len(c) else c[j]),pc[j],bc[:,j],(lab==j).sum());strata.append(r)
            if scheme=='D_quartile':cells[period,4]=(pc,bc)
        lab=np.searchsorted(cuts[10],d.D,side='left');cells[period,10]=eval_cells(d,lab,10)
        if period=='P2':
            for mi,(mo,g) in enumerate(d.groupby(d.day.str[:7],sort=True)):
                DRAW_KEY=100+mi
                a,bb=eval_cells(g,np.zeros(len(g),int),1);r,_=record(dict(month=mo,n_days=g.day.nunique()),a[0],bb[:,0],len(g));monthly.append(r)
            DRAW_KEY=pi
            threshold=d.D.quantile(.95);keep=d.D.le(threshold).to_numpy()
            # Zero moments for removed events preserve original full-period block draws for paired trimming.
            days,ix=np.unique(d.day.astype(str),return_inverse=True);m=moments(d)*keep[:,None]
            a=np.column_stack([np.bincount(ix,weights=m[:,j],minlength=len(days)) for j in range(18)])
            bb=np.concatenate([a[idx].sum(1) for idx in draws(len(days))]);r,tbs=record(dict(period=period,D95=threshold,n_days=len(days),removed=int((~keep).sum())),a.sum(0),bb,keep.sum());trim.append(r)
            trim.append(contrast(dict(comparison='trimmed_P2_minus_full_P2'),metrics(a.sum(0))-periodstats[period],tbs-periodbs[period]))
            trim.append(contrast(dict(comparison='trimmed_P2_minus_P1'),metrics(a.sum(0))-periodstats['P1'],tbs-periodbs['P1']))
    ref=pd.read_csv(upstream.OUT/'tables/lead_d_base.csv',float_precision='round_trip')
    for row in level:
        rr=ref[ref.base.eq('B1')&ref.event_type.eq('spot_dominant')&ref.period.eq(row['period'])]
        for leg in ['spot','perp']:
            r=rr[rr.leg.eq(leg)].iloc[0]
            for ours,theirs in [(leg+'_base_ic','ic_base'),(leg+'_full_ic','ic_full'),(leg+'_gain','gain'),('difference','diff_spot_minus_perp')]:
                err=abs(row[ours]-r[theirs]);rec.append(dict(period=row['period'],leg=leg,metric=ours,recomputed=row[ours],reference=r[theirs],abs_error=err,passed=err<=1e-9))
    change=[contrast(dict(comparison='P2_minus_P1'),periodstats['P2']-periodstats['P1'],periodbs['P2']-periodbs['P1'])]
    stratacomp=[]
    for scheme in ['D_quartile','q_interval']:
        p1,b1=stratacells['P1',scheme];p2,b2=stratacells['P2',scheme]
        for j in range(len(p1)):
            if min(p1[j,0],p2[j,0])<=0:continue
            stratacomp.append(contrast(dict(comparison='P2_minus_P1',scheme=scheme,bin=j+1),metrics(p2[j])-metrics(p1[j]),metrics(b2[:,j])-metrics(b1[:,j])))
    reweight=[];weights=[]
    for n in [4,10]:
        p1,b1=cells['P1',n];p2,b2=cells['P2',n]
        for src,tgt,ps,bs,pt,bt in [('P2','P1',p2,b2,p1,b1),('P1','P2',p1,b1,p2,b2)]:
            share=pt[:,0]/pt[:,0].sum();w=share/(ps[:,0]/ps[:,0].sum())
            # Reestimate both marginal bin shares on every replicate.
            wb=(bt[:,:,0]/bt[:,:,0].sum(1)[:,None])/(bs[:,:,0]/bs[:,:,0].sum(1)[:,None])
            cp=(ps*w[:,None]).sum(0);cb=(bs*wb[:,:,None]).sum(1)
            r,cbs=record(dict(source=src,target_D_distribution=tgt,bins=n),cp,cb,ps[:,0].sum());reweight.append(r)
            reweight.append(contrast(dict(source=src,target_D_distribution=tgt,bins=n,comparison='reweighted_minus_source'),metrics(cp)-periodstats[src],cbs-periodbs[src]))
            reweight.append(contrast(dict(source=src,target_D_distribution=tgt,bins=n,comparison='reweighted_minus_target'),metrics(cp)-periodstats[tgt],cbs-periodbs[tgt]))
            for j in range(n):weights.append(dict(source=src,target=tgt,bins=n,bin=j+1,source_n=ps[j,0],target_n=pt[j,0],weight=w[j]))
    # Independent event-level Pearson check of pooled moments.
    independent=[]
    for period,d in pdata.items():
        for leg in ['spot','perp']:
            for mode in ['base','full']:
                actual=np.corrcoef(d[leg+'_actual'].to_numpy(float),d[f'B1_{leg}_{mode}'].to_numpy(float))[0,1]
                j=NAMES.index(leg+'_'+mode+'_ic');err=abs(actual-periodstats[period][j]);independent.append(dict(period=period,leg=leg,mode=mode,abs_error=err,passed=err<1e-12))
    for name,rows in [('decomposition',level),('composition_quantiles',dist),('intraday_utc',hours),('stratified',strata),('stratified_P2_minus_P1',stratacomp),('monthly_P2',monthly),('trimmed_P2',trim),('reconciliation',rec),('P2_minus_P1',change),('D_reweighting',reweight),('D_weights',weights),('independent_checks',independent)]:save(rows,name)
    for r in manifest:
        st=Path(r['path']).stat();assert st.st_size==r['bytes'] and st.st_mtime_ns==r['mtime_ns']
    audit=dict(job=os.environ['SLURM_JOB_ID'],home_before=hb,home_after=homecheck(),elapsed_s=time.time()-start,maxrss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,seed=SEED,reps=REPS,block=7,inputs=manifest,all_reconciled=all(r['passed'] for r in rec),independent_checks=all(r['passed'] for r in independent),source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (OUT/'checks/audit.json').write_text(json.dumps(audit,indent=2));assert audit['all_reconciled'] and audit['independent_checks']
if __name__=='__main__':main()
