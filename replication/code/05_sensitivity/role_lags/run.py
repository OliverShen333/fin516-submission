"""Role-aligned lag restrictions; reuse slopes_direct and A bootstrap unchanged."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import analytic as _parity
import importlib.util
from pathlib import Path
BASE=Path(_fin_config.resolve('repo', ''))
spec=importlib.util.spec_from_file_location('slopes',BASE/'code/slopes_direct/run.py')
s=importlib.util.module_from_spec(spec);spec.loader.exec_module(s)
import os,sys,json,time,resource
import numpy as np
import pandas as pd
c,f,ev=s.c,s.f,s.ev
RES=BASE/'results/2026-12-08_role_lags'
s.RES=RES;f.OUT=RES
MONTHS=s.MONTHS;RET=s.RET
MODELS=['leader_lags_only','follower_lags_only','ret_only_roles','role10_only','ret_only']
quota=s.quota

def fit(tm):
    dest=RES/'predictions'/f'{tm}.parquet'
    if dest.exists():return
    quota();t=time.time();e,months=s.load(tm)
    tr0=f.trainmask(e,months);valid=e.driver.isin(['spot_dominant','perp_dominant']).to_numpy()
    tr=tr0&valid;te=e.month.eq(tm).to_numpy();spot=e.driver.eq('spot_dominant').to_numpy()
    assert e.start[te].min()-e.start[tr0].max()>=3600
    rp=s.OLD/(tm+'.parquet') if tm<'2026' else f.ROOT/'wf_v30_oos2026/A/signal'/(tm+'_h5.parquet')
    ref=pd.read_parquet(rp)
    assert ref.event_id.tolist()==e.loc[te,'event_id'].tolist()
    assert np.array_equal(ref.driver,e.loc[te,'driver'])
    out=ref[['event_id','month','day','start','sign','driver','D']].copy()
    tg=f.targets(e,5);checks=[];eq=[];designs={}
    for scale in ['bps','norm']:
        X=f.build(e,scale=='norm',1)[f.FULL]
        # Original market model: retain balanced training and exact preprocessing.
        p0=f.Prep().fit(X,tr0);A0=p0.transform(X,tr0);B0=p0.transform(X,te)
        ix0=p0.indices(RET,A0)
        # Matched market control: all preprocessing and target clipping on roles only.
        p=f.Prep().fit(X,tr);A=p.transform(X,tr);B=p.transform(X,te);ix=p.indices(RET,A)
        # Role columns replace the ten market lag slots BEFORE fitting the same Prep.
        R=X.copy()
        for j in range(1,6):
            sv=X[f's{j}_1s'].to_numpy();pv=X[f'p{j}_1s'].to_numpy()
            R[f's{j}_1s']=np.where(valid,np.where(spot,sv,pv),np.nan)
            R[f'p{j}_1s']=np.where(valid,np.where(spot,pv,sv),np.nan)
        pr=f.Prep().fit(R,tr);AR=pr.transform(R,tr);BR=pr.transform(R,te)
        specs={'ret_only':(A0[:,ix0],B0[:,ix0]),'ret_only_roles':(A[:,ix],B[:,ix])}
        for name,cols in [('leader_lags_only',RET[:5]),('follower_lags_only',RET[5:]),('role10_only',RET)]:
            ii=pr.indices(cols,AR);specs[name]=(AR[:,ii],BR[:,ii])
            designs[name]=[pr.names[i].replace('s','leader_',1) if pr.names[i].startswith('s') else pr.names[i].replace('p','follower_',1) if pr.names[i].startswith('p') else pr.names[i] for i in ii]
        for leg in ['cs','cp']:
            target=f'Y_{leg}_{scale}';y=tg[target]
            assert _parity.matches(ref[target+'_actual'].to_numpy(),y[te])
            out[target+'_actual']=y[te]
            checks.append(dict(month=tm,scale=scale,leg=leg,check='event_id_order_and_target',passed=True,n=len(ref),n_role_eval=int(valid[te].sum())))
            for name,(a,b) in specs.items():
                pred,beta=f.ols(a,f.clipy(y[tr0 if name=='ret_only' else tr]),b)
                out[target+'__'+name]=pred
                if name=='ret_only':
                    existing=ref[target+'__ret_only'].to_numpy() if tm<'2026' else pd.read_parquet(BASE/'results/2026-12-08_slopes_direct/predictions'/f'{tm}.parquet',columns=[target+'__ret_only'])[target+'__ret_only'].to_numpy()
                    err=float(np.max(abs(pred-existing)));ok=_parity.matches(existing,pred)
                    checks.append(dict(month=tm,scale=scale,leg=leg,check='original_ret_only_prediction',max_error=err,passed=ok,n=len(ref)))
                    assert ok,(tm,scale,leg,err)
            # A fixed column permutation is equivalent; event-varying permutations need not be.
            perm=[0]+list(range(6,11))+list(range(1,6))
            assert len(ix)==11
            fixed,_=f.ols(A[:,ix][:,perm],f.clipy(y[tr]),B[:,ix][:,perm])
            rolepred=out[target+'__role10_only'].to_numpy();market=out[target+'__ret_only_roles'].to_numpy()
            for drv in ['combined','spot_dominant','perp_dominant']:
                m=valid[te] if drv=='combined' else e.loc[te,'driver'].eq(drv).to_numpy()
                eq.append(dict(month=tm,scale=scale,leg=leg,driver=drv,n=int(m.sum()),role10_vs_market_max_abs=float(np.max(abs(rolepred[m]-market[m]))),role10_vs_market_rmse=float(np.sqrt(np.mean((rolepred[m]-market[m])**2))),fixed_permutation_max_abs=float(np.max(abs(fixed[m]-market[m])))))
        print('SCALE',tm,scale,flush=True)
    out.to_parquet(dest,index=False,compression='zstd')
    pd.DataFrame(eq).to_csv(RES/'checks'/f'equivalence_{tm}.csv',index=False)
    (RES/'checks'/f'fit_{tm}.json').write_text(json.dumps(dict(month=tm,training_months=months,n_train_original=int(tr0.sum()),n_train_roles=int(tr.sum()),n_balanced_excluded=int((tr0&~valid).sum()),train_counts=e.loc[tr,'driver'].value_counts().to_dict(),n_test=len(ref),n_eval_roles=int(valid[te].sum()),purge_s=int(e.start[te].min()-e.start[tr0].max()),checks=checks,design_names=designs,seconds=time.time()-t,maxrss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,job=os.environ['SLURM_JOB_ID']),indent=2))

def predictions(months):
    return pd.concat([pd.read_parquet(RES/'predictions'/f'{tm}.parquet') for tm in months],ignore_index=True)

def evaluate(k):
    quota();t=time.time();rows=[]
    scopes=[('2021-2025',p,drv) for p in c.PERIODS for drv in ['combined','spot_dominant','perp_dominant']]+[('2026','OOS2026',drv) for drv in ['combined','spot_dominant','perp_dominant']]
    for sample,period,driver in scopes[k::8]:
        a,b=c.PERIODS.get(period,('2026-01-01','2026-12-01'))
        d=predictions([m for m in MONTHS if a[:7]<=m<=b[:7]])
        mask=(d.day.astype(str)>=a)&(d.day.astype(str)<b)&d.driver.isin(['spot_dominant','perp_dominant'])
        if driver!='combined':mask&=d.driver.eq(driver)
        d=d[mask].reset_index(drop=True)
        # Paired differences use the same daily-block draw stream as A_baselines.
        for scale in ['bps','norm']:
            for leg in ['cs','cp']:
                for alias,src in [('O23','ret_only'),('T23','ret_only_roles')]:d[f'Y_{leg}_{scale}__{alias}']=d[f'Y_{leg}_{scale}__{src}']
        ev.MODELS=MODELS+['O23','T23']
        for role in ['following','leading']:
            for scale in ['bps','norm']:
                for row in ev.cell(d,period,driver,role,scale):
                    if row['model'] in ['O23','T23']:continue
                    row.update(sample=sample,driver_label={'spot_dominant':'spot_led','perp_dominant':'perp_led','combined':'combined'}[driver])
                    if sample=='2026':row['upstream_period']='OOS2026'
                    for base,new in [('O23','ret_only'),('T23','ret_only_roles')]:
                        for suf in ['','_lo','_hi']:row['vs'+new+'_ic'+suf]=row.pop('vs'+base+'_ic'+suf)
                    rows.append(row)
        print('SCOPE',sample,period,driver,len(d),time.time()-t,flush=True)
    pd.DataFrame(rows).to_csv(RES/'parts'/f'new_{k}.csv',index=False)

if __name__=='__main__':
    c.assert_job();k=int(os.environ.get('SLURM_ARRAY_TASK_ID',0))
    if sys.argv[1]=='fit':
        for tm in MONTHS[k::8]:fit(tm)
    elif sys.argv[1]=='eval':evaluate(k)
