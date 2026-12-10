"""Frozen h=5 scale diagnostics. Numerical entrypoints require Slurm."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
from pathlib import Path
import os, sys, json, time, resource, subprocess, itertools
import numpy as np
import pandas as pd
BASE=Path(_fin_config.resolve('repo', ''))
OUT=BASE/'results/2026-12-08_scale_diag'
ROOT=Path(_fin_config.resolve('data', 'derived/signal_dataset_v1'))
OLD=Path(_fin_config.resolve('data', 'derived/wf_v33_referee_pkg1/predictions'))
SEED=20261554; B=9999
GROUPS=['combined','spot_dominant','perp_dominant']
ROLES=['following','leading','CS','CP']
PERIODS={'ALL':('2021-01-01','2026-01-01'),'P1':('2021-01-01','2022-07-08'),'P2':('2022-07-08','2023-03-22'),'P3':('2023-03-22','2026-01-01'),'OOS2026':('2026-01-01','2026-12-01')}
MONTHS=pd.period_range('2021-01','2026-11',freq='M').astype(str).tolist()
def quota():
    used=int(subprocess.check_output(['du','-sx','-B1',_fin_config.resolve('user', '')]).split()[0])
    assert used<=9*1024**3,f'HOME ABOVE 9 GiB: {used}; STOP'
def save(d,path):d.to_csv(OUT/path,index=False,float_format='%.17g')
def load(sample,extra=False):
    frames=[]
    for m in MONTHS:
        if (m<'2026')!=(sample=='2021-2025'):continue
        p=ROOT/('wf_v21_final23/tasks' if m<'2026' else 'wf_v30_oos2026/A/signal')/(m+('_h5_trees.parquet' if m<'2026' else '_h5.parquet'))
        d=pd.read_parquet(p)
        cols=['event_id','D','sigma0','z']
        raw=pd.read_parquet(ROOT/('dev' if m<'2025' else 'lockbox_'+m[:4])/(m+'.parquet'),columns=cols)
        d=d.merge(raw.rename(columns={'D':'raw_D','z':'raw_z'}),on='event_id',validate='one_to_one')
        assert np.array_equal(d.D,d.raw_D)
        d['z']=d.D/d.sigma0
        assert np.allclose(d.z,d.raw_z,rtol=1e-12,atol=1e-12)
        for a,s in itertools.product(['cs','cp'],['bps','norm']):
            target=f'Y_{a}_{s}'
            for model in ['O23','T23']:d[target+'__'+model]=d[target+'__frozen__'+model]
            assert np.allclose(d[target+'_actual'],d[f'Y_{a}_bps_actual']/d.D if s=='norm' else d[target+'_actual'],rtol=1e-12,atol=1e-12)
        if extra:
            paths=[]
            if m<'2026':paths.append(OLD/(m+'.parquet'))
            paths.extend(BASE/'results'/folder/'predictions'/(m+'.parquet') for folder in ['2026-12-08_slopes_direct','2026-12-08_role_lags'])
            for q in paths:
                other=pd.read_parquet(q)
                assert np.array_equal(other.event_id,d.event_id)
                fresh=[col for col in other if col not in d]
                d=pd.concat([d,other[fresh]],axis=1)
            if m<'2026':
                nn=pd.read_parquet(ROOT/'wf_v21_final23/tasks'/(m+'_h5_mlp.parquet'))
                assert np.array_equal(nn.event_id,d.event_id)
                for a,s in itertools.product(['cs','cp'],['bps','norm']):d[f'Y_{a}_{s}__N23']=nn[f'Y_{a}_{s}__mlp']
            else:
                for a,s in itertools.product(['cs','cp'],['bps','norm']):d[f'Y_{a}_{s}__N23']=d[f'Y_{a}_{s}__frozen__N23']
        d=d[d.driver.isin(GROUPS[1:])].copy();d['day']=d.day.astype(str)
        frames.append(d)
    d=pd.concat(frames,ignore_index=True);assert d.event_id.is_unique
    return d
def arr(d,role,scale,model=None):
    suf='_actual' if model is None else '__'+model
    cs=d[f'Y_cs_{scale}'+suf].to_numpy(float);cp=d[f'Y_cp_{scale}'+suf].to_numpy(float)
    if role=='CS':return cs
    if role=='CP':return cp
    return np.where(d.driver.eq('spot_dominant') if role=='leading' else d.driver.ne('spot_dominant'),cs,cp)
def corr(a):
    n,x,y,xx,yy,xy=np.moveaxis(a,-1,0)
    with np.errstate(invalid='ignore',divide='ignore'):
        return (xy-x*y/n)/np.sqrt(np.maximum((xx-x*x/n)*(yy-y*y/n),0))
def moments(x,y):return np.column_stack([np.ones(len(x)),x,y,x*x,y*y,x*y])
def daily(ix,n,x,y):
    return np.column_stack([np.bincount(ix,weights=v,minlength=n) for v in moments(x,y).T])
def summarize(d,x,y,boot=True):
    """Three paired estimands with the exact A daily-block draw stream.

    Monthly mean bootstrap uses the SAME resampled days, recomputes monthly
    correlations, and averages available months among the fixed n>=200 set.
    Within-month demeaning uses original monthly centers (conditional CI).
    """
    days,ix=np.unique(d.day,return_inverse=True);nd=len(days)
    months,mi=np.unique(d.month,return_inverse=True);nm=len(months)
    dm=pd.Index(months).get_indexer(pd.Series(days).str[:7])
    ma=daily(mi,nm,x,y);count=ma[:,0];keep=count>=200
    mx=ma[:,1]/count;my=ma[:,2]/count
    a=daily(ix,nd,x,y);ac=daily(ix,nd,x-mx[mi],y-my[mi]);packed=np.column_stack([a,ac])
    mic=corr(ma);good=keep&np.isfinite(mic)
    points=[float(corr(a.sum(0))),float(corr(ac.sum(0))),float(np.mean(mic[good])) if good.any() else np.nan]
    details=[dict(month=m,n=int(count[j]),ic=mic[j],included=bool(good[j]),mean_actual=ma[j,2]/count[j],mean_prediction=ma[j,1]/count[j]) for j,m in enumerate(months)]
    if not boot:return points,None,details
    block=min(7,nd);nb=(nd+block-1)//block;rem=nd-(nb-1)*block
    pref=np.vstack([np.zeros((1,12)),np.cumsum(packed,axis=0)])
    full=pref[block:]-pref[:-block];tail=pref[rem:]-pref[:-rem]
    # Split each candidate block at month boundaries, preserving paired days.
    def segments(length):
        st=np.arange(nd-length+1);en=st+length
        first=dm[st];last=dm[en-1]
        # Seven observed days cannot skip a whole month in this liquid panel.
        assert np.max(last-first)<=1,(nd,length,months)
        boundary=np.searchsorted(dm,first+1)
        middle=np.minimum(en,boundary)
        return first,last,pref[middle,:6]-pref[st,:6],pref[en,:6]-pref[middle,:6]
    fs=segments(block);ts=segments(rem);rng=np.random.default_rng(SEED);draws=[]
    for k in range(0,B,128):
        size=min(128,B-k);starts=rng.integers(0,nd-block+1,(size,nb))
        sums=full[starts[:,:-1]].sum(1)+tail[starts[:,-1]]
        pm=np.zeros((size,nm,6));row=np.repeat(np.arange(size),nb)
        for segment,ss in [(fs,starts[:,:-1]),(ts,starts[:,-1:])]:
            nr=ss.shape[1];rr=np.repeat(np.arange(size),nr);st=ss.ravel()
            for mc,values in [(segment[0],segment[2]),(segment[1],segment[3])]:
                idx=rr*nm+mc[st]
                for j in range(6):pm[:,:,j]+=np.bincount(idx,weights=values[st,j],minlength=size*nm).reshape(size,nm)
        monthly=corr(pm);monthly[:,~good]=np.nan
        with np.errstate(invalid='ignore'):means=np.nanmean(monthly,axis=1)
        draws.append(np.column_stack([corr(sums[:,:6]),corr(sums[:,6:]),means]))
    return points,np.concatenate(draws),details
def rowbase(sample,period,driver,role,scale,model,d):
    return dict(sample=sample,period=period,driver=driver,role=role,scale=scale,model=model,month='ALL',horizon=5,n=len(d),days=d.day.nunique(),seed=SEED,reps=B,block_days=7,small_sample=(period=='P2' and driver=='perp_dominant'),leg=('spot' if role=='CS' else 'perp' if role=='CP' else 'role'))
def emit(rows,monthly,base,d,x,y,extra=None,retain=None):
    pt,bs,details=summarize(d,x,y)
    lim=np.nanquantile(bs,[.025,.975],axis=0)
    for j,method in enumerate(['pooled','within_month_demeaned','monthly_mean']):
        rows.append(dict(**base,**(extra or {}),ic_method=method,ic=pt[j],ic_lo=lim[0,j],ic_hi=lim[1,j],n_months_eligible=sum(q['included'] for q in details),excluded_months='|'.join(q['month'] for q in details if not q['included']),valid_bootstrap_draws=int(np.isfinite(bs[:,j]).sum())))
    if monthly is not None:
        monthly.extend({**base,**(extra or {}),**q} for q in details)
    if retain is not None:retain['|'.join(str(base[k]) for k in ['sample','period','driver','role','scale','model'])+'|'+str((extra or {}).get('bin_scheme','none'))]=bs
def residual(d,x,y):
    xr=x.copy();yr=y.copy();coeff=[]
    for m,ix in d.groupby('month').indices.items():
        D=d.D.to_numpy()[ix];A=np.column_stack([np.ones(len(ix)),D])
        bx=np.linalg.lstsq(A,x[ix],rcond=None)[0];by=np.linalg.lstsq(A,y[ix],rcond=None)[0]
        xr[ix]-=A@bx;yr[ix]-=A@by
        coeff.append(dict(month=m,n=len(ix),x_intercept=bx[0],x_D=bx[1],y_intercept=by[0],y_D=by[1]))
    return xr,yr,coeff
def core(k):
    sample,model,role,driver=list(itertools.product(['2021-2025','2026'],['T23','O23'],ROLES,GROUPS))[k]
    t=time.time();quota();d=load(sample);rows=[];monthly=[];desc=[];coef=[];retained={}
    cuts=pd.read_csv(OUT/'tables/cutpoints.csv')
    for period,(lo,hi) in PERIODS.items():
        if (period=='OOS2026')!=(sample=='2026'):continue
        allp=d[d.day.ge(lo)&d.day.lt(hi)].copy()
        for variable in ['D','z']:
            for scheme in ['fixed','period_quantile']:
                cc=cuts[cuts.variable.eq(variable)&cuts.scheme.eq(scheme)&cuts.period.eq('reference' if scheme=='fixed' else period)].cutpoint.to_numpy()
                assert len(cc)==3
                allp[variable+'_'+scheme]=np.searchsorted(cc,allp[variable],side='left')+1
        q=allp if driver=='combined' else allp[allp.driver.eq(driver)]
        q=q.reset_index(drop=True)
        for scale in ['bps','norm']:
            base=rowbase(sample,period,driver,role,scale,model,q)
            x=arr(q,role,scale,model);y=arr(q,role,scale)
            emit(rows,monthly,base,q,x,y,dict(bin_variable='overall',bin_scheme='none',quartile=0),retained)
            if scale=='bps':
                xr,yr,coeff=residual(q,x,y)
                coef.extend({**base,**v} for v in coeff)
                emit(rows,None,base,q,xr,yr,dict(bin_variable='D_residual',bin_scheme='monthly_linear_both',quartile=0),retained)
                emit(rows,None,base,q,x,yr,dict(bin_variable='D_residual',bin_scheme='monthly_linear_target_only',quartile=0),retained)
            for variable,scheme in itertools.product(['D','z'],['fixed','period_quantile']):
                # Binned IC is required for ALL / OOS; period bins also diagnose H1.
                for quartile,idx in q.groupby(variable+'_'+scheme).indices.items():
                    sub=q.iloc[idx];xx=x[idx];yy=y[idx]
                    ext=dict(bin_variable=variable,bin_scheme=scheme,quartile=quartile)
                    emit(rows,monthly,{**base,'n':len(sub),'days':sub.day.nunique()},sub,xx,yy,ext)
                    if scale=='norm':desc.append({**base,**ext,'n':len(sub),'mean_actual':yy.mean(),'sd_actual':yy.std(),'mean_prediction':xx.mean(),'sd_prediction':xx.std(),'ic':np.corrcoef(xx,yy)[0,1],'corr_actual_D':np.corrcoef(yy,sub.D)[0,1],'corr_actual_z':np.corrcoef(yy,sub.z)[0,1]})
            if scale=='norm':desc.append(dict(**base,bin_variable='overall',bin_scheme='none',quartile=0,mean_actual=y.mean(),sd_actual=y.std(),mean_prediction=x.mean(),sd_prediction=x.std(),ic=np.corrcoef(x,y)[0,1],corr_actual_D=np.corrcoef(y,q.D)[0,1],corr_actual_z=np.corrcoef(y,q.z)[0,1]))
        print('PERIOD',k,period,len(q),time.time()-t,flush=True)
    for name,items in [('core',rows),('monthly',monthly),('description',desc),('D_regressions',coef)]:save(pd.DataFrame(items),f'parts/{name}_{k}.csv')
    np.savez_compressed(OUT/'parts'/f'draws_{k}.npz',**retained)
    (OUT/'checks'/f'timing_core_{k}.json').write_text(json.dumps(dict(seconds=time.time()-t,maxrss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,job=os.environ['SLURM_JOB_ID'],sample=sample,model=model,role=role,driver=driver)))
def cutpoints():
    quota();ds={s:load(s) for s in ['2021-2025','2026']};rows=[]
    fixedD=pd.read_csv(BASE/'results/2026-12-06_pred_fall/tables/D_cutpoints.csv').D.to_numpy()
    for variable in ['D','z']:
        fixed=fixedD if variable=='D' else ds['2021-2025'][variable].quantile([.25,.5,.75]).to_numpy()
        for quantile,v in zip([.25,.5,.75],fixed):rows.append(dict(variable=variable,scheme='fixed',period='reference',quantile=quantile,cutpoint=v,reference_sample='pred_fall_2021-2026' if variable=='D' else '2021-2025'))
        for period,(lo,hi) in PERIODS.items():
            d=ds['2026' if period=='OOS2026' else '2021-2025'];q=d[d.day.ge(lo)&d.day.lt(hi)]
            for quantile,v in q[variable].quantile([.25,.5,.75]).items():rows.append(dict(variable=variable,scheme='period_quantile',period=period,quantile=quantile,cutpoint=v,reference_sample=period))
    save(pd.DataFrame(rows),'tables/cutpoints.csv')
if __name__=='__main__':
    assert os.environ.get('SLURM_JOB_ID'),'Slurm required'
    if sys.argv[1]=='cuts':cutpoints()
    elif sys.argv[1]=='core':core(int(os.environ['SLURM_ARRAY_TASK_ID']))
