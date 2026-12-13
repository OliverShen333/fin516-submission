"""Post-hoc restricted leader interactions; all numerical work runs in Slurm."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import analytic as _parity
import os, sys, json, time, resource, subprocess
from pathlib import Path
BASE=Path(_fin_config.resolve('repo', ''))
sys.path.insert(0,str(BASE/'code/referee_pkg1'))
import common_ref as c
import evaluate_a as ev
import numpy as np
import pandas as pd
f=c.f
RES=BASE/'results/2026-12-08_slopes_direct'
f.OUT=RES
OLD=Path(_fin_config.resolve('data', 'derived/wf_v33_referee_pkg1/predictions'))
MONTHS=c.MONTHS+[f'2026-{i:02}' for i in range(1,12)]
DEV=f.GROUPS['DEV']; RET=f.GROUPS['SPOT_LAGS']+f.GROUPS['PERP_LAGS']
SPECS={'dev_ret_inter':DEV+RET,'ret_inter':RET,'dev_inter':DEV}
def quota():
    used=int(subprocess.check_output(['du','-sx','-B1',_fin_config.resolve('user', '')]).split()[0])
    assert used<=9*1024**3, f'HOME ABOVE 9 GiB: {used}; STOP'
def load(tm):
    months=[str(pd.Period(tm,'M')-i) for i in range(12,0,-1)]
    if tm<'2026':return f.load(months+[tm],'slopes_'+tm),months
    paths=[f.ROOT/('dev' if m<'2025' else 'lockbox_'+m[:4])/(m+'.parquet') for m in months+[tm]]
    lagpaths=[f.ROOT/('wf_v30_oos2026/lags/K5' if m.startswith('2026') else 'lags_v4/K5')/(m+'.parquet') for m in months+[tm]]
    e=pd.concat([pd.read_parquet(p,columns=f.RAW) for p in paths],ignore_index=True)
    cols=['event_id']+[f'{a}{j}_h1' for a in 'sp' for j in range(1,6)]+[f'{n}_h{h}' for h in [1,5] for n in ['ys','yp','hist_ok']]
    lag=pd.concat([pd.read_parquet(p,columns=cols) for p in lagpaths],ignore_index=True)
    e=e.merge(lag,on='event_id',validate='one_to_one');ends=e.groupby('month').start.max().to_dict()
    e=e[e.hist_ok_h1&(e.start+5<=pd.Timestamp('2026-11-30 23:59:59',tz='UTC').timestamp())].reset_index(drop=True)
    e.attrs['raw_month_ends']=ends
    (RES/'checks'/f'inputs_slopes_{tm}.json').write_text(json.dumps(dict(months=months+[tm],paths=list(map(str,paths+lagpaths))),indent=2))
    return e,months
def fit(tm):
    dest=RES/'predictions'/f'{tm}.parquet'
    if dest.exists():return
    quota();t=time.time();e,months=load(tm);tr=f.trainmask(e,months);te=e.month.eq(tm).to_numpy()
    assert e.start[te].min()-e.start[tr].max()>=3600
    rp=OLD/(tm+'.parquet') if tm<'2026' else f.ROOT/'wf_v30_oos2026/A/signal'/(tm+'_h5.parquet')
    ref=pd.read_parquet(rp);assert ref.event_id.tolist()==e.loc[te,'event_id'].tolist()
    out=ref[['event_id','month','day','start','sign','driver','D']].copy();tg=f.targets(e,5);checks=[];coeff=[]
    for scale in ['bps','norm']:
        X=f.build(e,scale=='norm',1)[f.FULL];p=f.Prep().fit(X,tr);A=p.transform(X,tr);B=p.transform(X,te)
        specs={};names={}
        for name,cols in {'dev_ret':DEV+RET,'ret_only':RET}.items():
            ix=p.indices(cols,A);specs[name]=(A[:,ix],B[:,ix]);names[name]=[p.names[i] for i in ix]
        for name,cols in SPECS.items():
            ix=p.indices(cols+['drv_spot','drv_perp'],A)
            cont=[col for col in cols if col!='sign']
            ia=[X[d].to_numpy()[tr]*A[:,p.names.index(col)] for d in ['drv_spot','drv_perp'] for col in cont]
            ib=[X[d].to_numpy()[te]*B[:,p.names.index(col)] for d in ['drv_spot','drv_perp'] for col in cont]
            specs[name]=(np.column_stack([A[:,ix]]+ia),np.column_stack([B[:,ix]]+ib))
            names[name]=[p.names[i] for i in ix]+[d+':'+col for d in ['drv_spot','drv_perp'] for col in cont]
        for leg in ['cs','cp']:
            target=f'Y_{leg}_{scale}';y=tg[target];assert _parity.matches(ref[target+'_actual'].to_numpy(),y[te])
            if tm>='2026':out[target+'_actual']=y[te]
            for name,(a,b) in specs.items():
                pred,beta=f.ols(a,f.clipy(y[tr]),b)
                if name in ['dev_ret','ret_only'] and tm<'2026':
                    saved=ref[target+'__'+name].to_numpy()
                    err=float(np.max(abs(pred-saved)));ok=bool(np.all(_parity.close(saved,pred)))  # PLAN section 5 band, per cell
                    checks.append(dict(month=tm,scale=scale,leg=leg,model=name,max_prediction_error=err,passed=ok,n=len(ref)))
                    assert ok and len(pred)==len(saved),(tm,scale,leg,name,err)
                else:out[target+'__'+name]=pred
                if name in ['dev_ret','dev_ret_inter']:
                    bet=dict(zip(names[name],beta))
                    for drv in ['spot','perp']:
                        for col in DEV:
                            b0=bet.get(col,0.);bi=bet.get('drv_'+drv+':'+col,0.)
                            coeff.append(dict(month=tm,sample='2021-2025' if tm<'2026' else '2026',scale=scale,leg=leg,role='leading' if (drv=='spot')==(leg=='cs') else 'following',model=name,driver=drv+'_dominant',feature=col,beta_base=b0,beta_interaction=bi,beta_effective=b0+bi,sign=int(np.sign(b0+bi)),prep_sd=p.par[col][4],beta_original_units=(b0+bi)/p.par[col][4]))
        print('SCALE',tm,scale,flush=True)
    out.to_parquet(dest,index=False,compression='zstd')
    pd.DataFrame(coeff).to_csv(RES/'checks'/f'coef_{tm}.csv',index=False)
    (RES/'checks'/f'fit_{tm}.json').write_text(json.dumps(dict(month=tm,training_months=months,n_train=int(tr.sum()),n_test=int(te.sum()),purge_s=int(e.start[te].min()-e.start[tr].max()),checks=checks,design_names=names,seconds=time.time()-t,maxrss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,job=os.environ['SLURM_JOB_ID']),indent=2))
def predictions(months):
    ds=[]
    for tm in months:
        d=pd.read_parquet(RES/'predictions'/f'{tm}.parquet')
        if tm<'2026':
            old=pd.read_parquet(OLD/(tm+'.parquet'))
            cols=[col for col in old if col not in d]
            d=pd.concat([d,old[cols]],axis=1)
        ds.append(d)
    return pd.concat(ds,ignore_index=True)
def evaluate(k):
    quota();t=time.time()
    scopes=[('2021-2025',p,drv) for p in c.PERIODS for drv in ['combined','spot_dominant','perp_dominant']]+[('2026','OOS2026',drv) for drv in ['combined','spot_dominant','perp_dominant']]
    rows=[]
    for sample,period,driver in scopes[k::8]:
        a,b=c.PERIODS.get(period,('2026-01-01','2026-12-01'))
        d=predictions([m for m in MONTHS if a[:7]<=m<=b[:7]])
        mask=(d.day.astype(str)>=a)&(d.day.astype(str)<b)&d.driver.isin(['spot_dominant','perp_dominant'])
        if driver!='combined':mask&=d.driver.eq(driver)
        d=d[mask].reset_index(drop=True)
        ev.MODELS=list(SPECS)+['dev_ret','ret_only']+(['O23','T23'] if sample=='2021-2025' else [])
        if sample=='2026':
            # Reuse the evaluator's paired-reference machinery; these aliases are removed below.
            for scale in ['bps','norm']:
                for leg in ['cs','cp']:
                    for alias,src in [('O23','dev_ret'),('T23','ret_only')]:d[f'Y_{leg}_{scale}__{alias}']=d[f'Y_{leg}_{scale}__{src}']
            ev.MODELS+=['O23','T23']
        for role in ['following','leading']:
            for scale in ['bps','norm']:
                for row in ev.cell(d,period,driver,role,scale):
                    if row['model'] in ['O23','T23']:continue
                    row.update(sample=sample,driver_label={'spot_dominant':'spot_led','perp_dominant':'perp_led','combined':'combined'}[driver])
                    if sample=='2026':
                        row['upstream_period']='OOS2026'
                        for base,new in [('O23','dev_ret'),('T23','ret_only')]:
                            for suf in ['','_lo','_hi']:row['vs'+new+'_ic'+suf]=row.pop('vs'+base+'_ic'+suf)
                    rows.append(row)
        print('SCOPE',sample,period,driver,len(d),time.time()-t,flush=True)
    pd.DataFrame(rows).to_csv(RES/'parts'/f'new_{k}.csv',index=False)
if __name__=='__main__':
    c.assert_job();k=int(os.environ.get('SLURM_ARRAY_TASK_ID',0));mode=sys.argv[1]
    if mode=='fit':
        for tm in MONTHS[k::8]:fit(tm)
    elif mode=='eval':evaluate(k)
