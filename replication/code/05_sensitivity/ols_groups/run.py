"""OLS group removal and restricted models; upstream definitions are read-only.

All numerical execution requires Slurm. Monthly sufficient statistics retain
paired observed-day bootstrap information without storing another event panel.
"""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import analytic as _parity
from pathlib import Path
import os, sys, json, time, resource
import numpy as np
import pandas as pd

BASE = Path(_fin_config.resolve('repo', ''))
RES = BASE/'results/2026-12-07_ols_groups'
sys.path.insert(0, str(BASE/'code/final23_models'))
import common as f
f.OUT = RES
ROOT = f.ROOT
MONTHS = [f'{y}-{m:02d}' for y in range(2021,2027) for m in range(1,13) if y<2026 or m<=11]
COARSE = {'DEV':['log_D','log_sigma0','sign'], 'MOMENTUM':[f'{a}{j}_1s' for a in 'sp' for j in range(1,6)],
          'DRV':['q','drv_spot','drv_perp'], 'FORM':['spot_push','perp_push','log_form_s'], 'FUND':['fund','fund_x_sign','near30','log_to_settle']}
FINE = {'ln_D':['log_D'], 'ln_sigma':['log_sigma0'], 'sign':['sign'],
        'spot_lag1':['s1_1s'], 'spot_lags2_5':[f's{j}_1s' for j in range(2,6)],
        'perp_lag1':['p1_1s'], 'perp_lags2_5':[f'p{j}_1s' for j in range(2,6)],
        'q':['q'], 'driver_indicators':['drv_spot','drv_perp'],
        'push':['spot_push','perp_push'], 'ln_formation':['log_form_s'], 'FUND':COARSE['FUND']}
ONLY = {'dev_only':COARSE['DEV'], 'ret_only':COARSE['MOMENTUM'],
        'dev_ret':COARSE['DEV']+COARSE['MOMENTUM'], 'O23':f.FULL,
        'ln_D_only':['log_D'], 'ln_sigma_only':['log_sigma0'], 'sign_only':['sign'],
        'lag1_only':['s1_1s','p1_1s'], 'spot_lags_only':[f's{j}_1s' for j in range(1,6)],
        'perp_lags_only':[f'p{j}_1s' for j in range(1,6)], 'driver_only':COARSE['DRV'],
        'formation_only':COARSE['FORM'], 'funding_only':COARSE['FUND'],
        'dev_ret_driver':COARSE['DEV']+COARSE['MOMENTUM']+COARSE['DRV'],
        'dev_ret_formation':COARSE['DEV']+COARSE['MOMENTUM']+COARSE['FORM']}
SPECS = dict(ONLY)
for tag,groups in [('coarse',COARSE),('fine',FINE)]:
    for g,cols in groups.items(): SPECS[tag+'_'+g]=[c for c in f.FULL if c not in cols]
SPECS['constant'] = []
NAMES = list(SPECS)
SCOPES = ['ALL','combined','spot_dominant','perp_dominant']

def load(m):
    months=[str(pd.Period(m,'M')-i) for i in range(12,0,-1)]
    if m<'2026': return f.load(months+[m], 'ols_groups_'+m), months
    paths=[ROOT/('dev' if mo<'2025' else 'lockbox_'+mo[:4])/(mo+'.parquet') for mo in months+[m]]
    e=pd.concat([pd.read_parquet(p,columns=f.RAW) for p in paths],ignore_index=True)
    cols=['event_id']+[f'{a}{j}_h1' for a in 'sp' for j in range(1,6)]+[f'{n}_h{h}' for h in [1,5] for n in ['ys','yp','hist_ok']]
    lp=[ROOT/('wf_v30_oos2026/lags/K5' if mo.startswith('2026') else 'lags_v4/K5')/(mo+'.parquet') for mo in months+[m]]
    lag=pd.concat([pd.read_parquet(p,columns=cols) for p in lp],ignore_index=True)
    e=e.merge(lag,on='event_id',validate='one_to_one'); ends=e.groupby('month').start.max().to_dict()
    end=pd.Timestamp('2026-11-30 23:59:59',tz='UTC').timestamp()
    e=e[e.hist_ok_h1&(e.start+5<=end)].reset_index(drop=True); e.attrs['raw_month_ends']=ends
    (RES/'checks'/f'inputs_ols_groups_{m}.json').write_text(json.dumps({'months':months+[m],'paths':list(map(str,paths+lp))},indent=2))
    return e,months

def moment(y,p):
    return np.column_stack([np.ones(len(y)),y,y*y,p,p*p,y*p,(y-p)**2])

def fit(m):
    dest=RES/'monthly'/f'{m}.npz'
    if dest.exists(): print('EXISTS',m,flush=True); return
    t=time.time();e,months=load(m); tr=f.trainmask(e,months);te=e.month.eq(m).to_numpy()
    assert e.start[tr].max()+3600<=e.start[te].min()
    refpath=ROOT/('wf_v21_final23/tasks' if m<'2026' else 'wf_v30_oos2026/A/signal')/(m+('_h5_trees.parquet' if m<'2026' else '_h5.parquet'))
    ref=pd.read_parquet(refpath); test=e.loc[te].reset_index(drop=True)
    assert np.array_equal(test.event_id,ref.event_id)
    tg=f.targets(e,5); out={};audits=[]
    for scale in ['bps','norm']:
        X=f.build(e,scale=='norm',1)[f.FULL];prep=f.Prep().fit(X,tr)
        A=prep.transform(X,tr);B=prep.transform(X,te)
        indices=[prep.indices(SPECS[name],A) for name in NAMES]
        pred={};actual={}
        for leg in ['cs','cp']:
            target=f'Y_{leg}_{scale}'; y=tg[target]; actual[leg]=y[te]
            assert _parity.matches(ref[target+'_actual'].to_numpy(),y[te])
            clipped=f.clipy(y[tr])
            pred[leg]=np.column_stack([f.ols(A[:,j],clipped,B[:,j])[0] for j in indices])
            err=float(np.max(abs(pred[leg][:,NAMES.index('O23')]-ref[target+'__frozen__O23'].to_numpy())))
            audits.append(dict(month=m,scale=scale,leg=leg,n=len(test),max_prediction_error=err,passed=err<=1e-9))
            assert err<=1e-9,(m,target,err)
            if m<'2026':
                old=pd.read_parquet(Path(_fin_config.resolve('data', 'derived/wf_v33_referee_pkg1/predictions'))/(m+'.parquet'),columns=[target+'__'+name for name in ['dev_only','ret_only','dev_ret']])
                for name in ['dev_only','ret_only','dev_ret']:
                    ee=float(np.max(abs(pred[leg][:,NAMES.index(name)]-old[target+'__'+name].to_numpy())))
                    audits.append(dict(month=m,scale=scale,leg=leg,model=name,n=len(test),max_prediction_error=ee,passed=ee<=1e-9)); assert ee<=1e-9,(m,target,name,ee)
        spot=test.driver.eq('spot_dominant').to_numpy()
        for scope in SCOPES:
            mask=np.ones(len(test),bool) if scope=='ALL' else test.driver.isin(['spot_dominant','perp_dominant']).to_numpy() if scope=='combined' else test.driver.eq(scope).to_numpy()
            days,ix=np.unique(test.day.astype(str).to_numpy()[mask],return_inverse=True)
            for role in ['cs','cp','following','leading']:
                if role in ['cs','cp']: y=actual[role]; pp=pred[role]
                else:
                    choose=spot if role=='leading' else ~spot
                    y=np.where(choose,actual['cs'],actual['cp']);pp=np.where(choose[:,None],pred['cs'],pred['cp'])
                # Roles are undefined for balanced events: only physical legs have ALL output.
                if scope=='ALL' and role in ['following','leading']:continue
                mats=[]
                for j in range(len(NAMES)):
                    a=moment(y[mask],pp[mask,j]);mats.append(np.column_stack([np.bincount(ix,weights=a[:,k],minlength=len(days)) for k in range(7)]))
                key=f'{scope}__{role}__{scale}'
                out[key]=np.stack(mats,axis=1);out[key+'__days']=days.astype('U10')
        print('SCALE_DONE',m,scale,time.time()-t,flush=True)
    np.savez_compressed(dest,**out)
    (RES/'checks'/f'fit_{m}.json').write_text(json.dumps(dict(month=m,job=os.environ['SLURM_JOB_ID'],seconds=time.time()-t,maxrss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,audits=audits,training_months=months,n_train=int(tr.sum()),purge_s=int(e.start[te].min()-e.start[tr].max())),indent=2))
    print('FIT_DONE',m,time.time()-t,flush=True)

def boot(a,seed):
    n=len(a);b=min(7,n);nb=(n+b-1)//b;rem=n-(nb-1)*b
    pref=np.concatenate([np.zeros_like(a[:1]),np.cumsum(a,axis=0)],axis=0)
    full=pref[b:]-pref[:-b];tail=pref[rem:]-pref[:-rem];rng=np.random.default_rng(seed)
    for k in range(0,9999,128):
        starts=rng.integers(0,n-b+1,size=(min(128,9999-k),nb))
        yield full[starts[:,:-1]].sum(1)+tail[starts[:,-1]]

def metrics(a):
    n,y,yy,p,pp,yp,se=np.moveaxis(a,-1,0);vy=yy-y*y/n;vp=pp-p*p/n
    with np.errstate(divide='ignore',invalid='ignore'):
        return np.stack([(yp-y*p/n)/np.sqrt(np.maximum(vy*vp,0)),1-se/vy],axis=-1)

def aggregate(sample,pilot=False):
    months=['2021-01'] if pilot else [m for m in MONTHS if (m<'2026')==(sample=='2021-2025')]
    rowsA=[];rowsB=[];rowsC=[];extreme=[]
    # Bound memory to one sample/scope/role/scale at a time.
    for scope in SCOPES:
      for role in ['cs','cp','following','leading']:
       if scope=='ALL' and role in ['following','leading']:continue
       for scale in ['bps','norm']:
        key=f'{scope}__{role}__{scale}'
        aa=[];dd=[]
        for m in months:
            # The first pilot wrote object-typed day strings; these are our own local artifacts.
            with np.load(RES/'monthly'/f'{m}.npz',allow_pickle=True) as z:aa.append(z[key]);dd.extend(z[key+'__days'])
        a=np.concatenate(aa);assert len(set(dd))==len(dd)
        pt=metrics(a.sum(0));i=NAMES.index('O23');n=int(a[:,i,0].sum());days=len(a)
        common=dict(sample='pilot' if pilot else sample,subset=scope,target=role,scale=scale,horizon=5,n=n,days=days)
        if scope in ['ALL','combined'] and role in ['cs','cp']:
            draws=np.concatenate([metrics(v) for v in boot(a,20261253)])
            for tag,groups,rows in [('coarse',COARSE,rowsA),('fine',FINE,rowsB)]:
                for g,cols in groups.items():
                    j=NAMES.index(tag+'_'+g);delta=draws[:,i]-draws[:,j];ci=np.nanquantile(delta,[.025,.975],axis=0)
                    rows.append(dict(**common,primary_for_figure4=(scope==('ALL' if sample=='2021-2025' else 'combined')),group=g,features_removed='|'.join(cols),r2_full=pt[i,1],r2_drop=pt[j,1],delta_r2_pp=100*(pt[i,1]-pt[j,1]),delta_r2_pp_lo=100*ci[0,1],delta_r2_pp_hi=100*ci[1,1],ic_full=pt[i,0],ic_drop=pt[j,0],delta_ic=pt[i,0]-pt[j,0],delta_ic_lo=ci[0,0],delta_ic_hi=ci[1,0],valid_r2_draws=int(np.isfinite(delta[:,1]).sum()),valid_ic_draws=int(np.isfinite(delta[:,0]).sum()),bootstrap=9999,block_days=7,seed=20261253))
            j=NAMES.index('constant');extreme.append(dict(**common,r2_full=pt[i,1],r2_constant=pt[j,1],delta_r2_pp=100*(pt[i,1]-pt[j,1]),formula_r2_difference_pp=100*(a[:,j,6].sum()-a[:,i,6].sum())/(a[:,i,2].sum()-a[:,i,1].sum()**2/n)))
        if scope!='ALL':
            ids=[NAMES.index(name) for name in ONLY];ac=a[:,ids];draws=np.concatenate([metrics(v) for v in boot(ac,20261554)])
            ci=np.nanquantile(draws,[.025,.975],axis=0)
            for j,name in enumerate(ONLY):
                ix=NAMES.index(name);delta=draws[:,ids.index(i),0]-draws[:,j,0];di=np.nanquantile(delta,[.025,.975])
                base=NAMES.index('dev_ret');increment=draws[:,j,0]-draws[:,ids.index(base),0];inc_ci=np.nanquantile(increment,[.025,.975])
                rowsC.append(dict(**common,model=name,features='|'.join(ONLY[name]),ic=pt[ix,0],ic_lo=ci[0,j,0],ic_hi=ci[1,j,0],r2_centered=pt[ix,1],r2_centered_lo=ci[0,j,1],r2_centered_hi=ci[1,j,1],ic_full=pt[i,0],delta_ic_full_minus_model=pt[i,0]-pt[ix,0],delta_ic_lo=di[0],delta_ic_hi=di[1],increment_ic_vs_dev_ret=pt[ix,0]-pt[base,0],increment_ic_vs_dev_ret_lo=inc_ci[0],increment_ic_vs_dev_ret_hi=inc_ci[1],bootstrap=9999,block_days=7,seed=20261554))
        print('AGG_CELL',sample,scope,role,scale,n,flush=True)
    suffix='pilot' if pilot else sample
    for name,rows in [('A',rowsA),('B',rowsB),('C',rowsC),('extreme',extreme)]:pd.DataFrame(rows).to_csv(RES/'parts'/f'{name}_{suffix}.csv',index=False)

if __name__=='__main__':
    assert os.environ.get('SLURM_JOB_ID'),'Numerical work must run under Slurm'
    for folder in ['monthly','parts','checks','logs','tables']:(RES/folder).mkdir(parents=True,exist_ok=True)
    mode=sys.argv[1]
    if mode=='pilot':fit('2021-01');aggregate('2021-2025',True)
    elif mode=='month':fit(sys.argv[2])
    elif mode=='fit':
        for m in MONTHS[int(os.environ.get('SLURM_ARRAY_TASK_ID',0))::8]:fit(m)
    elif mode=='aggregate':aggregate(sys.argv[2])
