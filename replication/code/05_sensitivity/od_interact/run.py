"""Frozen specification diagnostic; numerical execution is Slurm-only."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import analytic as _parity
from pathlib import Path
import os, sys, json, time, resource, importlib.util, hashlib, ast
import numpy as np
import pandas as pd
BASE=Path(_fin_config.resolve('repo', ''))
OUT=BASE/'results/2026-12-08_od_interact'
sys.path.insert(0,str(BASE/'code/final23_models'))
import common as f
spec=importlib.util.spec_from_file_location('slopes_upstream',BASE/'code/slopes_direct/run.py')
s=importlib.util.module_from_spec(spec);spec.loader.exec_module(s)
s.RES=OUT;f.OUT=OUT
MONTHS=s.MONTHS
SCALED=[f'{a}{j}_1s' for a in 'sp' for j in range(1,6)]+['spot_push','perp_push']
UNSCALED=[c for c in f.FULL if c not in SCALED]
MODELS=['O23','O23_A','O23_type','O23_A_type','dev_ret','dev_ret_inter','T23']
PERIODS={'2021-2025':('2021-01-01','2026-01-01'),'P1':('2021-01-01','2022-07-08'),'P2':('2022-07-08','2023-03-22'),'P3':('2023-03-22','2026-01-01'),'2026':('2026-01-01','2026-12-01')}
SEED=20261552;REPS=9999
def save(d,path):d.to_csv(OUT/path,index=False,float_format='%.17g')
def quota():s.quota()
def prepare(X,tr,te):
    # Same train-only transformations as common.Prep, applied to new raw products.
    names=['intercept'];aa=[np.ones(tr.sum())];bb=[np.ones(te.sum())];pars={}
    for c in X:
        v=X[c].to_numpy(float);vt=v[tr];ok=np.isfinite(vt)
        med=np.median(vt[ok]) if ok.any() else 0.;z=np.where(ok,vt,med)
        lo,hi=np.quantile(z,[.005,.995]);z=np.clip(z,lo,hi);mu=z.mean();sd=z.std() or 1.
        pars[c]=dict(median=med,lo=lo,hi=hi,mean=mu,sd=sd,missing=bool((~ok).any()))
        for sel,out in [(tr,aa),(te,bb)]:
            vv=v[sel];miss=~np.isfinite(vv);out.append((np.clip(np.where(miss,med,vv),lo,hi)-mu)/sd)
            if (~ok).any():out.append(miss.astype(float))
        names.append(c)
        if (~ok).any():names.append('miss_'+c)
    A=np.column_stack(aa);B=np.column_stack(bb);ix=[0]+[i for i in range(1,A.shape[1]) if A[:,i].std()>1e-12]
    return A[:,ix],B[:,ix],[names[i] for i in ix],pars
def solve(A,y,B,audits,**tags):
    ix=[0]+[i for i in range(1,A.shape[1]) if A[:,i].std()>1e-12]
    a=A[:,ix];b=B[:,ix];G=a.T@a;w=np.linalg.eigvalsh(G);keep=w>1e-12*w.max()
    pred,beta=f.ols(a,y,b)
    assert np.isfinite(pred).all()
    audits.append(dict(**tags,n_train=len(y),columns=a.shape[1],rank=int(keep.sum()),nullity=int((~keep).sum()),effective_gram_condition=float(w.max()/w[keep].min()),max_abs_beta=float(abs(beta).max()),max_abs_prediction=float(abs(pred).max()) if len(pred) else 0.))
    return pred
def fit(k):
    quota();tm=MONTHS[k];dest=OUT/'parts'/f'daily_{tm}.npz'
    assert not dest.exists(),dest
    t=time.time();e,months=s.load(tm);tr=f.trainmask(e,months);te=e.month.eq(tm).to_numpy();test=e.loc[te].reset_index(drop=True)
    refpath=f.ROOT/('wf_v21_final23/tasks' if tm<'2026' else 'wf_v30_oos2026/A/signal')/(tm+('_h5_trees.parquet' if tm<'2026' else '_h5.parquet'))
    ref=pd.read_parquet(refpath);assert np.array_equal(ref.event_id,test.event_id)
    old=pd.read_parquet(s.OLD/(tm+'.parquet')) if tm<'2026' else None
    slopes=pd.read_parquet(BASE/'results/2026-12-08_slopes_direct/predictions'/(tm+'.parquet'))
    assert np.array_equal(slopes.event_id,ref.event_id)
    X=f.build(e,True,1)[f.FULL];prep=f.Prep().fit(X,tr);ZA=prep.transform(X,tr);ZB=prep.transform(X,te);ix=prep.indices(f.FULL,ZA);A=ZA[:,ix];B=ZB[:,ix]
    products=X[UNSCALED].div(e.D,axis=0).add_prefix('invD__');products['invD']=1/e.D
    IA,IB,inames,pars=prepare(products,tr,te);AA=np.column_stack([A,IA[:,1:]]);BB=np.column_stack([B,IB[:,1:]])
    tg=f.targets(e,5);checks=[];audits=[];out={}
    mask=test.driver.isin(['spot_dominant','perp_dominant']).to_numpy();days,di=np.unique(test.day.astype(str).to_numpy()[mask],return_inverse=True);out['days']=days.astype('U10')
    for leg in ['cs','cp']:
        target=f'Y_{leg}_norm';y=tg[target];assert _parity.matches(ref[target+'_actual'].to_numpy(),y[te]);cy=f.clipy(y[tr]);pred={}
        for model,a,b in [('O23',A,B),('O23_A',AA,BB)]:pred[model]=solve(a,cy,b,audits,model=model,leg=leg,driver='all')
        err=float(abs(pred['O23']-ref[target+'__frozen__O23']).max());assert err<1e-9,(tm,leg,err)
        checks.append(dict(month=tm,leg=leg,max_prediction_error=err,passed=err<1e-9))
        for model,a,b in [('O23_type',A,B),('O23_A_type',AA,BB)]:
            pp=np.full(te.sum(),np.nan)
            for drv in e.driver.unique():
                ta=e.driver.to_numpy()[tr]==drv;tb=e.driver.to_numpy()[te]==drv
                pp[tb]=solve(a[ta],cy[ta],b[tb],audits,model=model,leg=leg,driver=drv)
            assert np.isfinite(pp).all();pred[model]=pp
        pred['dev_ret']=(old if old is not None else slopes)[target+'__dev_ret'].to_numpy()
        pred['dev_ret_inter']=slopes[target+'__dev_ret_inter'].to_numpy();pred['T23']=ref[target+'__frozen__T23'].to_numpy()
        mats=[]
        for model in MODELS:
            x=pred[model][mask];yy=y[te][mask];vals=[np.ones(mask.sum()),x,yy,x*x,yy*yy,x*yy]
            mats.append(np.column_stack([np.bincount(di,weights=v,minlength=len(days)) for v in vals]))
        out[leg]=np.stack(mats,axis=1)
    np.savez_compressed(dest,**out)
    save(pd.DataFrame(checks),f'checks/reproduction_{tm}.csv');save(pd.DataFrame(audits),f'checks/design_{tm}.csv')
    (OUT/'checks'/f'fit_{tm}.json').write_text(json.dumps(dict(month=tm,job=os.environ['SLURM_JOB_ID'],n_train=int(tr.sum()),n_test=int(te.sum()),purge_s=float(e.start[te].min()-e.start[tr].max()),training_months=months,seconds=time.time()-t,maxrss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,base_names=[prep.names[i] for i in ix],new_names=inames,product_preprocessing=pars),indent=2))
    print('DONE',tm,time.time()-t,flush=True)
def corr(a):
    n,x,y,xx,yy,xy=np.moveaxis(a,-1,0)
    with np.errstate(divide='ignore',invalid='ignore'):return (xy-x*y/n)/np.sqrt(np.maximum((xx-x*x/n)*(yy-y*y/n),0))
def draws(a):
    nd=len(a);block=min(7,nd);nb=(nd+block-1)//block;rem=nd-(nb-1)*block
    pref=np.concatenate([np.zeros_like(a[:1]),np.cumsum(a,axis=0)]);full=pref[block:]-pref[:-block];tail=pref[rem:]-pref[:-rem];rng=np.random.default_rng(SEED)
    for k in range(0,REPS,128):
        starts=rng.integers(0,nd-block+1,(min(128,REPS-k),nb));yield corr(full[starts[:,:-1]].sum(1)+tail[starts[:,-1]])
def evaluate(k):
    quota();sample,leg=[(p,l) for p in PERIODS for l in ['cs','cp']][k];lo,hi=PERIODS[sample];aa=[];dd=[]
    for tm in MONTHS:
        if lo[:7]<=tm<=hi[:7]:
            with np.load(OUT/'parts'/f'daily_{tm}.npz') as z:
                m=(z['days']>=lo)&(z['days']<hi);aa.append(z[leg][m]);dd.extend(z['days'][m])
    a=np.concatenate(aa);assert len(dd)==len(set(dd));pt=corr(a.sum(0));bs=np.concatenate(list(draws(a)));ci=np.quantile(bs,[.025,.975],axis=0);rows=[]
    gap=pt[MODELS.index('T23')]-pt[0];deltas=bs-bs[:,0,None];dci=np.quantile(deltas,[.025,.975],axis=0)
    for j,model in enumerate(MODELS):rows.append(dict(model=model,leg={'cs':'spot','cp':'perp'}[leg],sample=sample,n=int(a[:,j,0].sum()),ic=pt[j],lo=ci[0,j],hi=ci[1,j],delta_vs_O23=pt[j]-pt[0],delta_lo=dci[0,j],delta_hi=dci[1,j],share_of_gap_closed=(pt[j]-pt[0])/gap if gap>.01 else np.nan,seed=SEED,reps=REPS))
    save(pd.DataFrame(rows),f'parts/eval_{k}.csv')
    # Conditional effect of A after event-type slopes, on identical paired draws.
    j=MODELS.index('O23_A_type');i=MODELS.index('O23_type');ci2=np.quantile(bs[:,j]-bs[:,i],[.025,.975])
    save(pd.DataFrame([dict(sample=sample,leg={'cs':'spot','cp':'perp'}[leg],increment=pt[j]-pt[i],lo=ci2[0],hi=ci2[1],gap_T23_O23=gap,unexplained_gap=pt[-1]-pt[j],unexplained_share=(pt[-1]-pt[j])/gap if gap>.01 else np.nan)]),f'parts/conditional_{k}.csv')
    print('EVALUATED',sample,leg,len(dd),flush=True)
if __name__=='__main__':
    assert os.environ.get('SLURM_JOB_ID'),'Slurm required'
    k=int(os.environ.get('SLURM_ARRAY_TASK_ID',0))
    if sys.argv[1]=='fit':fit(k)
    elif sys.argv[1]=='eval':evaluate(k)
