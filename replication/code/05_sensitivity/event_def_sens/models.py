"""Unchanged final23 preprocessing, inner validation, tree grid and OLS."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import sys, os, time, json, resource
import numpy as np
import pandas as pd
from event_def_pipeline import BASE, ROOT, OUT, RES, MONTHS, quota, variant_root
sys.path.insert(0,str(BASE/'code/final23_models'))
import common as c
import fit_trees as trees

def features(e):
    sg=e.sign.to_numpy();f={k:e[k] for k in ['log_D','log_sigma0','sign','q']}
    for a in 'sp':
        for j in range(1,6):f[f'{a}{j}_1s']=e[f'{a}{j}_h1']*sg
    f['drv_spot']=(e.driver=='spot_dominant').astype(float);f['drv_perp']=(e.driver=='perp_dominant').astype(float)
    f['spot_push']=e.spot_push_bps;f['perp_push']=e.perp_push_bps;f['log_form_s']=np.log1p(e.formation_seconds)
    f['fund']=np.where(e.funding_valid,e.funding_bps,np.nan);f['fund_x_sign']=f['fund']*sg;f['near30']=(e.to_settlement_s<=1800).astype(float);f['log_to_settle']=np.log1p(e.to_settlement_s)
    return pd.DataFrame(f)[c.FULL]

def main(variant,k):
    quota();begin=time.time();dest=variant_root(variant);(dest/'predictions').mkdir(exist_ok=True);(dest/'model_checks').mkdir(exist_ok=True)
    tm=MONTHS[k+12];months=MONTHS[k:k+12];e=pd.concat([pd.read_parquet(dest/'events'/f'{mo}.parquet') for mo in months+[tm]],ignore_index=True)
    ends=e.groupby('month').start.max().to_dict();cut=pd.Timestamp('2025-12-31 23:59:59' if tm<'2026' else '2026-11-30 23:59:59',tz='UTC').timestamp()
    e=e.loc[e.hist_ok_h1.to_numpy(bool)&(e.start+5<=cut)].reset_index(drop=True);e.attrs['raw_month_ends']=ends
    tr=c.trainmask(e,months);te=(e.month==tm).to_numpy();it=c.trainmask(e,months[:10]);iv=e.month.isin(months[10:]).to_numpy()
    assert e.start[tr].max()+3600<=e.start[te].min() and e.start[it].max()+3600<=e.start[iv].min()
    X=features(e);p=c.Prep().fit(X,tr);q=c.Prep().fit(X,it);A=p.transform(X,tr);B=p.transform(X,te);C=q.transform(X,it);V=q.transform(X,iv)
    ai=[j for j in range(1,A.shape[1]) if A[:,j].std()>1e-12];ci=[j for j in range(1,C.shape[1]) if C[:,j].std()>1e-12]
    out=e.loc[te,['event_id','month','day','start','sign','driver','D']].reset_index(drop=True);trials=[];checks=[]
    for leg in ['cs','cp']:
        yr=e.sign.to_numpy()*e['ys_h5' if leg=='cs' else 'yp_h5'].to_numpy()*(1 if leg=='cs' else -1)
        y=c.clipy(yr[tr]);v=c.clipy(yr[it]);mu=y.mean();sd=y.std() or 1.;cm=v.mean();cs=v.std() or 1.;target=f'Y_{leg}_bps'
        out[target+'_actual']=yr[te];out[target+'_L0']=mu;out[target+'__frozen__O23']=c.ols(A[:,[0]+ai],y,B[:,[0]+ai])[0]
        tt=[trees.tune(C[:,ci],(v-cm)/cs,V[:,ci],(yr[iv]-cm)/cs,conf,600) for conf in trees.EXP];r=min(tt,key=lambda z:z['loss']);trials.extend(dict(target=target,**z) for z in tt)
        model=trees.HistGradientBoostingRegressor(**trees.params((r['lr'],r['leaves'],r['depth'])),max_iter=r['best_iter']);model.fit(A[:,ai],(y-mu)/sd);out[target+'__frozen__T23']=model.predict(B[:,ai])*sd+mu
        print('MODEL',variant,tm,leg,time.time()-begin,flush=True)
    if variant=='base':
        refpath=ROOT/'derived/signal_dataset_v1'/('wf_v21_final23/tasks' if tm<'2026' else 'wf_v30_oos2026/A/signal')/(tm+('_h5_trees.parquet' if tm<'2026' else '_h5.parquet'))
        ref=pd.read_parquet(refpath);assert np.array_equal(out.event_id,ref.event_id)
        for col in out.columns:
            if col.startswith('Y_'):
                err=float(abs(out[col]-ref[col]).max());checks.append(dict(month=tm,field=col,n=len(out),max_abs_error=err,passed=err<=1e-9))
        pd.DataFrame(checks).to_csv(dest/'model_checks'/f'{tm}.csv',index=False,float_format='%.17g')
        assert all(r['passed'] for r in checks),f'BASELINE MODEL PARITY FAILED {tm}: stop and ask'
    path=dest/'predictions'/f'{tm}.parquet';assert not path.exists();out.to_parquet(path,index=False)
    pd.DataFrame(trials).to_csv(dest/'model_checks'/f'{tm}_trials.csv',index=False)
    (dest/'model_checks'/f'{tm}_timing.json').write_text(json.dumps(dict(seconds=time.time()-begin,maxrss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,job=os.environ['SLURM_JOB_ID'],month=tm,cpus=int(os.environ['SLURM_CPUS_PER_TASK']))))

if __name__=='__main__':
    assert os.environ.get('SLURM_JOB_ID')
    index=int(os.environ['SLURM_ARRAY_TASK_ID'])
    if sys.argv[1]=='variants':
        from event_def_pipeline import VARIANTS
        variant=list(VARIANTS)[1+index//12]
        for k in range((index%12)*6,min(71,(index%12+1)*6)):main(variant,k)
    else:main(sys.argv[1],index)
