"""Read fixed D23 outputs; compute monthly summaries without fitting models."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
from pathlib import Path
import os, sys, json, time, hashlib, math
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from numba import njit, prange, set_num_threads

BASE=Path(_fin_config.resolve('repo', ''))
RES=BASE/'results/2026-12-05_delay23_monthly'
SRC=Path(_fin_config.resolve('data', 'derived/signal_dataset_v1/wf_v24_delay23'))
SCR=Path(_fin_config.resolve('data', 'derived/delay23_monthly'))
MONTHS=[f'{y}-{m:02d}' for y in range(2021,2026) for m in range(1,13)]
SEED=20261206; REPS=9999; THETA=['all','0','1','2']
PERIODS={'P0':('2021-01-01','2022-07-08'),'P1':('2022-07-08','2023-03-22'),'P2a':('2023-03-22','2024-01-01'),'P2b':('2024-01-01','2025-01-01'),'P2c':('2025-01-01','2026-01-01')}
manifest=[]; fingerprints=[]

def sha(p):
    digest=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):digest.update(chunk)
    return digest.hexdigest()

def write(df,name,pilot=False):
    out=(SCR/'pilot' if pilot else RES/'tables')/name
    with out.open('x') as f: df.to_csv(f,index=False)

def read_month(kind,month,columns=None):
    assert month in MONTHS and kind in ['monthly','cache']
    p=SRC/kind/(month+'.parquet'); assert '/2026-' not in str(p)
    manifest.append(str(p));fingerprints.append(dict(path=str(p),sha_before=sha(p)))
    return pd.read_parquet(p,columns=columns)

def draws(nd):
    b=min(3,nd); nb=math.ceil(nd/b)
    rng=np.random.default_rng(SEED)
    ix=(rng.integers(0,nd-b+1,size=(REPS,nb))[:,:,None]+np.arange(b)).reshape(REPS,-1)[:,:nd]
    w=np.zeros((REPS,nd),dtype=np.int16)
    np.add.at(w,(np.arange(REPS)[:,None],ix),1)
    return w

def moments(x,y):
    return np.column_stack([np.ones(len(x)),x,y,x*x,y*y,x*y])

def metrics(a):
    n,sx,sy,sxx,syy,sxy=np.moveaxis(a,-1,0)
    with np.errstate(divide='ignore',invalid='ignore'):
        vx=sxx-sx*sx/n; vy=syy-sy*sy/n; cv=sxy-sx*sy/n
        return np.stack([cv/np.sqrt(vx*vy),cv/vx,sy/n-(cv/vx)*sx/n],axis=-1)

def ci(a,n):
    return tuple(np.nanquantile(a,[.025,.975])) if n>=30 and np.isfinite(a).any() else (np.nan,np.nan)

def aggregate(a,di,nd):
    out=np.zeros((nd,a.shape[1])); np.add.at(out,di,a); return out

@njit(parallel=True,cache=True)
def rank_boot(w,di,x,y,ox,oy):
    nr=w.shape[0]; ne=len(x); out=np.empty(nr)
    for r in prange(nr):
        rx=np.empty(ne); ry=np.empty(ne)
        for order,vals,ranks in ((ox,x,rx),(oy,y,ry)):
            total=0.; a=0
            while a<ne:
                b=a+1
                while b<ne and vals[order[b]]==vals[order[a]]: b+=1
                cnt=0.
                for j in range(a,b): cnt+=w[r,di[order[j]]]
                rank=total+(cnt+1.)/2.
                for j in range(a,b): ranks[order[j]]=rank
                total+=cnt; a=b
        n=0.; sx=0.; sy=0.; sxx=0.; syy=0.; sxy=0.
        for j in range(ne):
            wt=w[r,di[j]]; xx=rx[j]; yy=ry[j]
            n+=wt; sx+=wt*xx; sy+=wt*yy; sxx+=wt*xx*xx; syy+=wt*yy*yy; sxy+=wt*xx*yy
        vx=sxx-sx*sx/n if n>0 else 0.; vy=syy-sy*sy/n if n>0 else 0.
        out[r]=(sxy-sx*sy/n)/np.sqrt(vx*vy) if vx>0 and vy>0 else np.nan
    return out

def assoc(x,y,di,w,rank=False):
    a=aggregate(moments(x,y),di,w.shape[1]); raw=metrics(a.sum(0)); boot=metrics(w@a)
    result={}
    for i,k in enumerate(['ic','slope','intercept']):
        lo,hi=ci(boot[:,i],len(x)); result.update({k:raw[i],k+'_lo':lo,k+'_hi':hi})
    if rank:
        result['rank_ic']=metrics(moments(rankdata(x),rankdata(y)).sum(0))[0]
        rb=rank_boot(w,di,x,y,np.argsort(x),np.argsort(y))
        result['rank_ic_lo'],result['rank_ic_hi']=ci(rb,len(x))
    return result

def point_ic(x,y):
    return metrics(moments(x,y).sum(0))[0]

def process(month,pilot=False):
    t0=time.perf_counter(); pred=read_month('monthly',month)
    cols=['event_id']+[f'{k}_1_{h}_{leg}' for h in [1,5] for k in ['y','s'] for leg in ['cs','cp']]
    cache=read_month('cache',month,cols+[f'{k}_L1_h{h}' for h in [1,5] for k in ['g','no_entry','boundary']])
    assert cache.event_id.is_unique
    out=[]; ics=[]; counts=[]; periods=[]; pooled=[]; checks=[]
    for h in [5,1]:
        d=pred[pred.h==h].copy(); assert d.event_id.is_unique
        n_before=len(d); d=d.merge(cache,on='event_id',how='left',validate='one_to_one',indicator=True)
        assert len(d)==n_before and (d['_merge']=='both').all()
        g=d.g_L1.to_numpy(); no=d.no_entry_L1.to_numpy(bool); bd=d.boundary_L1.to_numpy(bool)
        assert np.allclose(g,d[f'g_L1_h{h}'],atol=0,rtol=0,equal_nan=True)
        assert np.array_equal(no,d[f'no_entry_L1_h{h}']) and np.array_equal(bd,d[f'boundary_L1_h{h}'])
        ok=~no&~bd&np.isfinite(g); assert np.array_equal(ok,np.isfinite(g))
        counts.append(dict(month=month,h=h,n=len(d),valid=int(ok.sum()),no_entry=int(no.sum()),boundary=int(bd.sum())))
        days,di=np.unique(d.day.to_numpy(),return_inverse=True); w=draws(len(days))
        yl=d[f'y_1_{h}_cs'].to_numpy()+d[f'y_1_{h}_cp'].to_numpy()
        sg=d[f's_1_{h}_cs'].to_numpy()+d[f's_1_{h}_cp'].to_numpy()
        assert np.allclose(g,sg,atol=1e-9,rtol=0,equal_nan=True)
        assert np.isfinite(yl[ok]).all()
        for model in ['T23','O23']:
            x=d[f'x_{model}_L1'].to_numpy(); assert np.isfinite(x[ok]).all()
            assert np.allclose(x,d[f'p_1_cs_{model}']+d[f'p_1_cp_{model}'],atol=1e-9,rtol=0,equal_nan=True)
            for th in THETA:
                sel=x>=(-np.inf if th=='all' else float(th)); mask=sel&ok; nn=int(mask.sum())
                a=aggregate(np.column_stack([np.ones(nn),g[mask],yl[mask],x[mask]]),di[mask],len(days))
                sims=w@a
                with np.errstate(divide='ignore',invalid='ignore'): av=sims[:,1:]/sims[:,:1]
                row=dict(month=month,h=h,model=model,theta=th,n=nn,n_selected=int(sel.sum()),n_events=len(d),no_entry=int((sel&no).sum()),boundary=int((sel&bd).sum()),n_days=len(days),small=nn<30)
                for i,key in enumerate(['mean_g','mean_log','mean_x']):
                    row[key]=float(a[:,i+1].sum()/nn) if nn else np.nan
                    row[key+'_lo'],row[key+'_hi']=ci(av[:,i],nn)
                row.update(median_g=float(np.median(g[mask])) if nn else np.nan,positive_share=float((g[mask]>0).mean()) if nn else np.nan)
                out.append(row)
            for target,y in [('simple_sum',g),('log_sum',yl),('log_cs',d[f'y_1_{h}_cs'].to_numpy()),('log_cp',d[f'y_1_{h}_cp'].to_numpy()),('simple_cs',d[f's_1_{h}_cs'].to_numpy()),('simple_cp',d[f's_1_{h}_cp'].to_numpy())]:
                px=x if target.endswith('sum') else d[f'p_1_{target.split("_")[1]}_{model}'].to_numpy()
                ar=assoc(px[ok],y[ok],di[ok],w,rank=target=='simple_sum')
                ics.append(dict(month=month,h=h,model=model,target=target,n=int(ok.sum()),**ar))
                ts=pd.to_datetime(d.start,unit='s',utc=True)
                for per,(lo,hi) in PERIODS.items():
                    mm=ok&(ts>=pd.Timestamp(lo,tz='UTC')).to_numpy()&(ts<pd.Timestamp(hi,tz='UTC')).to_numpy()
                    if mm.any():
                        periods.append(dict(month=month,h=h,model=model,target=target,period=per,n=int(mm.sum()),ic=point_ic(px[mm],y[mm])))
                        if target=='simple_sum':periods.append(dict(month=month,h=h,model=model,target='rank_sum',period=per,n=int(mm.sum()),ic=point_ic(rankdata(px[mm]),rankdata(y[mm]))))
            z=pd.DataFrame(dict(month=month,h=h,model=model,day=d.day.to_numpy()[ok],x=x[ok],simple=g[ok],log=yl[ok]))
            pooled.append(z)
        checks.append(dict(month=month,h=h,merged=n_before,unique_ids=d.event_id.nunique(),g_max_error=float(np.nanmax(abs(g-sg))),passed=True))
    print('MONTH',month,'elapsed_s',round(time.perf_counter()-t0,3),flush=True)
    return out,ics,counts,periods,pooled,checks

def main(pilot=False):
    set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK','4')))
    started=time.time(); bundles=[[],[],[],[],[],[]]
    for month in MONTHS[:1] if pilot else MONTHS:
        for acc,new in zip(bundles,process(month,pilot)): acc.extend(new)
    monthly,ics,counts,per,parts,checks=bundles
    for rows,name in [(monthly,'monthly_returns.csv'),(ics,'monthly_ic.csv'),(counts,'monthly_counts.csv'),(per,'period_monthly_ic.csv'),(checks,'merge_checks.csv')]:write(pd.DataFrame(rows),name,pilot)
    if pilot:
        # Independent exact-rank weighted bootstrap verification on a tied toy sample.
        x=np.array([1.,1.,3.,4.,6.]); y=np.array([5.,2.,2.,1.,3.]); di=np.array([0,0,1,1,2]); w=np.array([[2,0,1],[0,2,1]],dtype=np.int16)
        got=rank_boot(w,di,x,y,np.argsort(x),np.argsort(y))
        want=[]
        for ww in w:
            ids=np.repeat(np.arange(len(x)),ww[di]); want.append(point_ic(rankdata(x[ids]),rankdata(y[ids])))
        assert np.allclose(got,want,atol=1e-12)
        write(pd.DataFrame(dict(got=got,independent=want,error=abs(got-want))),'rank_boot_validation.csv',True)
    else:
        pool=pd.concat(parts,ignore_index=True); monthly=pd.DataFrame(monthly); ics=pd.DataFrame(ics)
        rows=[]; bins=[]; pooledic=[]; diffs=[]
        for (h,model),d in pool.groupby(['h','model'],sort=False):
            x=d.x.to_numpy(); g=d.simple.to_numpy(); yl=d.log.to_numpy(); days,di=np.unique(d.day.to_numpy(),return_inverse=True); w=draws(len(days))
            for th in THETA:
                m=x>=(-np.inf if th=='all' else float(th)); n=int(m.sum()); a=aggregate(np.column_stack([np.ones(n),x[m],g[m],yl[m]]),di[m],len(days)); s=w@a
                with np.errstate(divide='ignore',invalid='ignore'): sm=s[:,1:]/s[:,:1]
                r=dict(h=h,model=model,theta=th,n=n)
                for k,v in [('mean_x',x[m]),('mean_g',g[m]),('mean_log',yl[m])]:r[k]=v.mean() if n else np.nan
                for i,k in enumerate(['mean_x','mean_g','mean_log']):r[k+'_lo'],r[k+'_hi']=ci(sm[:,i],n)
                rows.append(r)
            edges=np.unique(np.quantile(x,np.linspace(0,1,21))); labels=np.clip(np.searchsorted(edges,x,side='right')-1,0,len(edges)-2)
            for target,y in [('simple',g),('log',yl)]:
                ar=assoc(x,y,di,w)
                rank=point_ic(rankdata(x),rankdata(y))
                subset=ics[(ics.h==h)&(ics.model==model)&(ics.target==target+'_sum')]
                pooledic.append(dict(h=h,model=model,target=target,n=len(x),rank_ic=rank,monthly_ic_mean=subset.ic.mean(),monthly_rank_ic_mean=subset.rank_ic.mean() if target=='simple' else np.nan,**ar))
                for b in range(len(edges)-1):
                    m=labels==b; nn=int(m.sum()); a=aggregate(np.column_stack([np.ones(nn),x[m],y[m]]),di[m],len(days)); ss=w@a
                    with np.errstate(divide='ignore',invalid='ignore'): avg=ss[:,1:]/ss[:,:1]
                    xl,xh=ci(avg[:,0],nn); lo,hi=ci(avg[:,1],nn)
                    bins.append(dict(h=h,model=model,target=target,bin=b+1,n=nn,n_bins=len(edges)-1,x_lo=edges[b],x_hi=edges[b+1],mean_x=x[m].mean(),mean_actual=y[m].mean(),mean_x_lo=xl,mean_x_hi=xh,actual_lo=lo,actual_hi=hi))
            delta=g-yl
            diffs.append(dict(h=h,model=model,n=len(x),mean_log=yl.mean(),mean_simple=g.mean(),mean_difference=delta.mean(),mean_abs_difference=abs(delta).mean(),max_abs_difference=abs(delta).max()))
        write(pd.DataFrame(rows),'pooled_returns.csv');write(pd.DataFrame(pooledic),'pooled_ic_calibration.csv');write(pd.DataFrame(bins),'calibration_bins.csv');write(pd.DataFrame(diffs),'return_definition_difference.csv')
        # Exact summary reconciliation, no rounded values.
        old=pd.read_csv(BASE/'results/2026-12-05_delay23/tables/summary.csv',dtype={'theta':str})
        old=old[(old.group_type=='all')&(old.L==1)&(old.selection=='delay')&old.theta.isin(THETA)].copy();old['model']=old.base_model
        merged=pd.DataFrame(rows).merge(old[['h','model','theta','n','mean_g']],on=['h','model','theta'],suffixes=('','_source'),validate='one_to_one')
        merged['n_error']=merged.n-merged.n_source;merged['mean_error']=merged.mean_g-merged.mean_g_source;merged['passed']=(merged.n_error==0)&(abs(merged.mean_error)<=1e-9)
        write(merged,'summary_reconciliation.csv'); assert len(merged)==16 and merged.passed.all()
        oldc=pd.read_csv(BASE/'results/2026-12-05_delay23/tables/target_missing_by_month.csv');oldc=oldc[(oldc.L==1)&oldc.month.isin(MONTHS)]
        merged=pd.DataFrame(counts).merge(oldc,on=['month','h'],suffixes=('','_source'),validate='one_to_one')
        for k in ['n','valid','no_entry','boundary']:merged[k+'_error']=merged[k]-merged[k+'_source']
        merged['passed']=(merged[[k+'_error' for k in ['n','valid','no_entry','boundary']]]==0).all(axis=1)
        write(merged,'count_reconciliation.csv');assert len(merged)==120 and merged.passed.all()
        od=pd.read_csv(BASE/'results/2026-12-05_delay23/tables/return_definition_difference.csv');od=od[(od.L==1)&(od.leg=='sum')]
        diff=pd.DataFrame(diffs).merge(od,on='h',suffixes=('','_source'))
        diff['max_error']=diff[[k for k in ['mean_log','mean_simple','mean_difference','mean_abs_difference','max_abs_difference']]].sub(diff[[k+'_source' for k in ['mean_log','mean_simple','mean_difference','mean_abs_difference','max_abs_difference']]].set_axis(['mean_log','mean_simple','mean_difference','mean_abs_difference','max_abs_difference'],axis=1)).abs().max(axis=1)
        diff['passed']=diff.max_error<1e-9;write(diff,'definition_reconciliation.csv');assert diff.passed.all()
        stability=[]
        for key,dd in pd.DataFrame(per).groupby(['h','model','target','period']):
            dd=dd.sort_values('month'); v=np.where(dd.n>=1000,dd.ic,np.nan); idx=np.array([pd.Period(m,'M').ordinal for m in dd.month]); ok=np.isfinite(v); nn=int(ok.sum()); mu=np.nanmean(v) if nn else np.nan; sd=np.nanstd(v,ddof=1) if nn>=2 else np.nan; within=np.mean(abs(v[ok]-mu)<=.05) if nn else np.nan; jumps=np.where(np.diff(idx)==1,abs(np.diff(v)),np.nan); mx=np.nanmax(jumps) if np.isfinite(jumps).any() else np.nan; trend=np.polyfit(idx[ok]-idx[ok].min(),v[ok],1)[0]*nn if nn>=2 else np.nan
            grade='single' if key[-1]=='P1' else ('insufficient' if nn<2 else ('volatile' if sd>.08 or mx>.15 else ('steady' if sd<=.04 and within>=.8 and (not np.isfinite(mx) or mx<=.10) else 'moderate')))
            stability.append(dict(zip(['h','model','target','period'],key),mean=mu,std=sd,within_tolerance=within,max_adjacent_change=mx,slope_times_months=trend,drift=abs(trend)>.05,grade=grade,n_months=nn))
        write(pd.DataFrame(stability),'stability.csv')
        oldcur=pd.read_csv(BASE/'results/2026-12-05_final23_models/tables/monthly_curves.csv')
        oldcur=oldcur[(oldcur.driver=='combined')&(oldcur.scale=='bps')&oldcur.model.isin(['O23','T23'])&oldcur.metric.isin(['ic','rank_ic'])]
        oldcur['reference_definition']='final23_models original role; not sum of two leg predictions';write(oldcur,'x0_reference_monthly.csv')
        # Counts that should be called out, not selected after looking at a plot.
        flags=[]
        for key,d in monthly.groupby(['h','model','theta']):
            v=d.sort_values('month').mean_g.to_numpy();flags.append(dict(zip(['h','model','theta'],key),negative_months=int((v<0).sum()),positive_months=int((v>0).sum()),adjacent_sign_flips=int((v[:-1]*v[1:]<0).sum()),small_months=int((d.n<30).sum()),empty_months=int((d.n==0).sum())))
        write(pd.DataFrame(flags),'monthly_flags.csv')
    for row in fingerprints:row.update(sha_after=sha(Path(row['path'])),unchanged=row['sha_before']==sha(Path(row['path'])))
    assert all(row['unchanged'] for row in fingerprints)
    write(pd.DataFrame(fingerprints),'input_hashes.csv',pilot)
    mf=SCR/'pilot/input_manifest.txt' if pilot else RES/'checks/input_manifest.txt'
    with mf.open('x') as f:f.write('\n'.join(manifest)+'\n')
    elapsed=time.time()-started
    with (SCR/'pilot/runtime.json' if pilot else RES/'checks/runtime.json').open('x') as f:json.dump(dict(elapsed_s=elapsed,months=1 if pilot else 60,seed=SEED,reps=REPS,job=os.environ.get('SLURM_JOB_ID')),f,indent=2)
    print('DONE',elapsed,flush=True)

if __name__=='__main__':main('--pilot' in sys.argv)
