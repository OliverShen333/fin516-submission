"""Frozen event ratio robustness, all numerical work requires Slurm."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
from pathlib import Path
import sys, os, json, time, resource, hashlib
import numpy as np
import pandas as pd
from scipy.stats import trim_mean

BASE=Path(_fin_config.resolve('repo', ''))
OUT=BASE/'results/2026-12-06_ratio_robust'
WORK=Path(_fin_config.resolve('data', 'ratio_robust_20261206'))
CACHE=Path(_fin_config.resolve('data', 'derived/signal_dataset_v1/wf_v32_sensitivity/events.parquet'))
sys.path.insert(0,str(_fin_config.PACKAGE_DIR/'code/05_sensitivity/sensitivity'))
import compute as legacy
# This file is run as __main__; import compute resolves the frozen sensitivity module.
PERIODS={'P1':('2021-01-01','2022-07-08'),'P2':('2022-07-08','2023-03-22'),
 'P3a':('2023-03-22','2024-01-01'),'P3b':('2024-01-01','2025-01-01'),
 'P3c':('2025-01-01','2026-01-01'),'2026':('2026-01-01','2026-12-01')}
REPS=9999

def write(d,p):
    p=Path(p)
    if p.exists(): raise FileExistsError(p)
    pd.DataFrame(d).to_csv(p,index=False)

def weighted_stats(x, day_index, w, total_sum):
    """Exact median/1% trimmed mean of the integer-replicated event sample."""
    ew=w[day_index]; c=np.cumsum(ew); n=int(c[-1]); k=n//100
    ranks=np.array([(n-1)//2,n//2,k,n-k-1])
    a,b,lo,hi=np.searchsorted(c,ranks,side='right')
    median=(x[a]+x[b])/2
    low_sum=np.dot(x[:lo],ew[:lo])+x[lo]*(k-(c[lo-1] if lo else 0))
    high_count=n-k
    high_sum=np.dot(x[hi+1:],ew[hi+1:])+x[hi]*(c[hi]-high_count)
    return median,(total_sum-low_sum-high_sum)/(n-2*k)

def check_weighted():
    # Independent literal expansion checks cover ties, odd/even samples and trimming.
    rng=np.random.default_rng(17)
    for n in [3,100,127,401]:
        x=np.sort(rng.normal(size=n)); ix=rng.integers(0,7,n); w=rng.integers(0,4,7)
        literal=np.repeat(x,w[ix]); got=weighted_stats(x,ix,w,literal.sum())
        assert np.allclose(got,[np.median(literal),trim_mean(literal,.01)],rtol=0,atol=1e-12)

def load():
    e=pd.read_parquet(CACHE)
    assert e.event_id.is_unique
    assert (legacy.labels(e.q.to_numpy(),'main')==e.driver).all()
    e=e[e.day.ge('2021-01-01')&e.day.lt('2026-12-01')&e.driver.ne('balanced')].copy()
    assert np.isfinite(e.D).all() and e.D.gt(0).all()
    spot=e.driver.eq('spot_dominant')
    e['F5']=np.where(spot,e.CP,e.CS); e['L5']=np.where(spot,e.CS,e.CP)
    return e

def cell(z,period,driver,edges):
    ar=legacy.cv['daily'](z,5)
    result=legacy.cv['summarize'](ar,5,7,dict(period=period,driver=driver))
    days,di=np.unique(z.day.to_numpy(),return_inverse=True)
    w=legacy.cv['weights'](len(days),5,7)
    rows=[]; qs=[]; quart=[]; extremes=[]
    for role in ['F','L']:
        leg=z[role+'5'].to_numpy(); den=z.D.to_numpy(); r=leg/den
        missing=int(np.isnan(r).sum()); infinite=int(np.isinf(r).sum())
        if missing or infinite: raise ValueError(dict(period=period,driver=driver,role=role,missing=missing,infinite=infinite))
        order=np.argsort(r,kind='stable'); x=r[order]; sdi=di[order]
        ds=np.bincount(di,r,minlength=len(days)); counts=np.bincount(di,minlength=len(days))
        sums=w@ds; means=sums/(w@counts)
        bs=np.empty((REPS,2))
        for j in range(REPS): bs[j]=weighted_stats(x,sdi,w[j].astype(np.int64),sums[j])
        row=dict(period=period,driver=driver,role=role,n=len(z),sum_D=result['sum_D'],sum_leg=result['sum_'+role],
                 sum_ratio=result[role+'_ratio'],sum_ratio_lo=result[role+'_ratio_lo'],sum_ratio_hi=result[role+'_ratio_hi'],
                 mean=r.mean(),median=np.median(r),trimmed_mean=trim_mean(r,.01),
                 observed_days=len(days),D_nonpositive=int((den<=0).sum()),r_missing=missing,r_infinite=infinite,
                 seed=20261752,block_days=7,reps=REPS)
        for key,vals in [('mean',means),('median',bs[:,0]),('trimmed_mean',bs[:,1])]:
            row[key+'_lo'],row[key+'_hi']=np.quantile(vals,[.025,.975])
        rows.append(row)
        q=dict(period=period,driver=driver,role=role,n=len(z),D_min=den.min(),D_max=den.max(),r_min=r.min(),r_max=r.max())
        for p,v in zip([10,50,90,99],np.quantile(den,[.1,.5,.9,.99])): q['D_p'+str(p)]=v
        for p,v in zip([1,5,25,50,75,95,99],np.quantile(r,[.01,.05,.25,.5,.75,.95,.99])): q['r_p'+str(p)]=v
        tail=(r<=q['r_p1'])|(r>=q['r_p99']); cut=np.quantile(den,.1)
        q.update(tail_n=int(tail.sum()),tail_D_median=np.median(den[tail]),tail_D_bottom_decile_share=float((den[tail]<=cut).mean()),tail_D_lt1_share=float((den[tail]<1).mean()),all_D_lt1_share=float((den<1).mean()))
        qs.append(q)
        for side,ii in [('min',np.argmin(r)),('max',np.argmax(r))]:
            v=z.iloc[ii]; extremes.append(dict(period=period,driver=driver,role=role,side=side,event_id=v.event_id,day=v.day,D=den[ii],leg=leg[ii],r=r[ii],q=v.q,D_percentile=float((den<=den[ii]).mean())))
        bins=np.searchsorted(edges,den,side='right')
        for b in range(4):
            ix=bins==b
            quart.append(dict(period=period,driver=driver,role=role,D_quartile=b+1,n=int(ix.sum()),D_low=0 if b==0 else edges[b-1],D_high=np.inf if b==3 else edges[b],sum_D=den[ix].sum(),sum_leg=leg[ix].sum(),sum_ratio=leg[ix].sum()/den[ix].sum(),mean=r[ix].mean()))
    return rows,qs,quart,extremes

def run(period):
    t=time.time(); check_weighted(); legacy.initialize(); e=load()
    edges=np.quantile(e.D,[.25,.5,.75])
    if period=='pilot':
        z=e[e.month.eq('2021-01')]; name='pilot'
    else:
        a,b=PERIODS[period]; z=e[e.day.ge(a)&e.day.lt(b)]; name=period
    allrows=[[],[],[],[]]
    for driver in ['perp_dominant','spot_dominant']:
        parts=cell(z[z.driver.eq(driver)],period,driver,edges)
        for dest,part in zip(allrows,parts): dest.extend(part)
        print(period,driver,'done',time.time()-t,flush=True)
    for suffix,rows in zip(['ratio','quantiles','quartile','extremes'],allrows): write(rows,WORK/'parts'/f'{name}_{suffix}.csv')
    meta=dict(period=period,job=os.environ['SLURM_JOB_ID'],seconds=time.time()-t,peak_rss_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,D_global_quartiles=edges.tolist(),n=len(z),weighted_checks=4)
    (WORK/'parts'/f'{name}_done.json').write_text(json.dumps(meta,indent=2))
    print(json.dumps(meta),flush=True)

if __name__=='__main__':
    assert os.environ.get('SLURM_JOB_ID'), 'Slurm required'
    run(sys.argv[1])
