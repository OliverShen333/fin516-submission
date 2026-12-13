# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import analytic as _parity
from run import *
MODELS=['dev_only','ln_D_only','ln_sigma_only','sign_only','ret_only','lag1_only','spot_lags_only','perp_lags_only','leader_lags_only','follower_lags_only','funding_only','dev_ret','O23','ols_spline','dev_inter','ret_inter','dev_ret_inter','ols_inter','ols_inter_spline','T23','N23']
LABELS=['Deviation only','ln D only','ln sigma only','Direction only','Returns only','Latest return of each market','Five spot lags','Five perpetual lags','Five leader lags','Five follower lags','Funding only','Deviation and returns','OLS all features','OLS nonlinear in D/sigma','Separate slopes: deviation','Separate slopes: returns','Separate slopes: deviation and returns','Separate slopes: all features','Separate slopes: nonlinear D/sigma','Trees','Neural net']
def fit2026(k):
    quota();m=f'2026-{k+1:02d}';t=time.time()
    sys.path.insert(0,str(BASE/'code/slopes_direct'));import run as localrun
    # Import by explicit path because this script already imports scale_diag.run.
    import importlib.util
    spec=importlib.util.spec_from_file_location('upstream_slopes',BASE/'code/slopes_direct/run.py');s=importlib.util.module_from_spec(spec);spec.loader.exec_module(s)
    s.RES=OUT;s.f.OUT=OUT;f=s.f
    sys.path.insert(0,str(BASE/'code/referee_pkg1'));from fit import spline
    e,months=s.load(m);tr=f.trainmask(e,months);te=e.month.eq(m).to_numpy()
    ref=pd.read_parquet(ROOT/'wf_v30_oos2026/A/signal'/(m+'_h5.parquet'))
    assert np.array_equal(ref.event_id,e.loc[te,'event_id'])
    out=ref[['event_id']].copy();tg=f.targets(e,5);audits=[]
    for scale in ['bps','norm']:
        X=f.build(e,scale=='norm',1)[f.FULL];p=f.Prep().fit(X,tr);A=p.transform(X,tr);B0=p.transform(X,te);ix=p.indices(f.FULL,A)
        cont=[c for c in f.FULL if c not in ['sign','drv_spot','drv_perp','near30']]
        IA=np.column_stack([X[drv].to_numpy()[tr]*A[:,p.names.index(c)] for drv in ['drv_spot','drv_perp'] for c in cont]);IB=np.column_stack([X[drv].to_numpy()[te]*B0[:,p.names.index(c)] for drv in ['drv_spot','drv_perp'] for c in cont])
        sa=[];sb=[]
        for c in ['log_D','log_sigma0']:
            v=A[:,p.names.index(c)];w=B0[:,p.names.index(c)];knots=np.quantile(v,[.1,.35,.65,.9]);sa.append(spline(v,knots));sb.append(spline(w,knots))
        SA=np.column_stack(sa);SB=np.column_stack(sb)
        specs={'ols_spline':(np.column_stack([A[:,ix],SA]),np.column_stack([B0[:,ix],SB])),'ols_inter':(np.column_stack([A[:,ix],IA]),np.column_stack([B0[:,ix],IB])),'ols_inter_spline':(np.column_stack([A[:,ix],IA,SA]),np.column_stack([B0[:,ix],IB,SB]))}
        for leg in ['cs','cp']:
            target=f'Y_{leg}_{scale}';y=tg[target];assert _parity.matches(ref[target+'_actual'].to_numpy(),y[te])
            control,_=f.ols(A[:,ix],f.clipy(y[tr]),B0[:,ix]);err=np.max(abs(control-ref[target+'__frozen__O23']))
            assert err<1e-9,(m,target,err)
            audits.append(dict(month=m,scale=scale,leg=leg,n=len(ref),max_prediction_error=err,passed=err<1e-9,purge_seconds=int(e.start[te].min()-e.start[tr].max())))
            for model,(a,b) in specs.items():out[target+'__'+model]=f.ols(a,f.clipy(y[tr]),b)[0]
    out.to_parquet(OUT/'parts'/f'oos_extra_{m}.parquet',index=False,compression='zstd')
    save(pd.DataFrame(audits),f'checks/oos_fit_{m}.csv')
    (OUT/'checks'/f'timing_fit_{m}.json').write_text(json.dumps(dict(seconds=time.time()-t,job=os.environ['SLURM_JOB_ID'],maxrss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)))
def pooled(d,x,y):
    days,ix=np.unique(d.day,return_inverse=True);a=daily(ix,len(days),x,y);nd=len(a);block=min(7,nd);nb=(nd+block-1)//block;rem=nd-(nb-1)*block
    pref=np.vstack([np.zeros((1,6)),np.cumsum(a,axis=0)]);full=pref[block:]-pref[:-block];tail=pref[rem:]-pref[:-rem];rng=np.random.default_rng(SEED);bs=[]
    for k in range(0,B,128):
        st=rng.integers(0,nd-block+1,(min(128,B-k),nb));bs.append(corr(full[st[:,:-1]].sum(1)+tail[st[:,-1]]))
    lim=np.nanquantile(np.concatenate(bs),[.025,.975]);return float(corr(a.sum(0))),*lim
def table(k):
    quota();t=time.time();sample,role,driver=list(itertools.product(['2021-2025','2026'],['CS','CP'],GROUPS))[k];d=load(sample,True)
    if sample=='2026':
        extra=pd.concat([pd.read_parquet(OUT/'parts'/f'oos_extra_2026-{m:02d}.parquet') for m in range(1,12)],ignore_index=True)
        d=d.merge(extra,on='event_id',validate='one_to_one')
    if driver!='combined':d=d[d.driver.eq(driver)].reset_index(drop=True)
    # All simple OLS fits already have exact physical-leg daily sufficient stats.
    C=pd.read_csv(BASE/'results/2026-12-07_ols_groups/tables/C_ols_only_models.csv',float_precision='round_trip')
    A=pd.read_csv(BASE/'results/2026-12-06_referee_pkg1/tables/A_baselines.csv',float_precision='round_trip')
    rows=[];checks=[]
    for model,scale in itertools.product(MODELS,['bps','norm']):
        q=C[C['sample'].eq(sample)&C.model.eq(model)&C.target.eq('cs' if role=='CS' else 'cp')&C.scale.eq(scale)&C.subset.eq(driver)]
        r=A[A.period.eq('ALL')&A.model.eq(model)&A.role.eq(role)&A.scale.eq(scale)&A.driver.eq(driver)] if sample=='2021-2025' else pd.DataFrame()
        base=rowbase(sample,'ALL' if sample=='2021-2025' else 'OOS2026',driver,role,scale,model,d)
        if len(q)==1:
            src=q.iloc[0];rows.append(dict(**base,ic=src.ic,ic_lo=src.ic_lo,ic_hi=src.ic_hi,source='C_ols_only_models.csv (exact copy)'))
        elif len(r)==1:
            src=r.iloc[0];rows.append(dict(**base,ic=src.ic,ic_lo=src.ic_lo,ic_hi=src.ic_hi,source='A_baselines.csv (exact copy)'))
        else:
            x=arr(d,role,scale,model);y=arr(d,role,scale);point,lo,hi=pooled(d,x,y)
            rows.append(dict(**base,ic=point,ic_lo=lo,ic_hi=hi,source='frozen event predictions' if model!='ols_inter_spline' or sample!='2026' else '2026 supplemental OLS'))
        # Where an event cache exists, independent event IC reconciles copied rows.
        if f'Y_cs_{scale}__{model}' in d:
            x=arr(d,role,scale,model);y=arr(d,role,scale);point=np.corrcoef(x,y)[0,1];delta=point-rows[-1]['ic'];checks.append(dict(**base,reference_ic=rows[-1]['ic'],event_ic=point,ic_diff=delta,passed=abs(delta)<1e-9));assert abs(delta)<1e-9,(sample,model,role,scale,driver,delta)
    save(pd.DataFrame(rows),f'parts/table_{k}.csv');save(pd.DataFrame(checks),f'checks/table_event_reconciliation_{k}.csv')
    (OUT/'checks'/f'timing_table_{k}.json').write_text(json.dumps(dict(seconds=time.time()-t,job=os.environ['SLURM_JOB_ID'],maxrss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)))
if __name__=='__main__':
    assert os.environ.get('SLURM_JOB_ID');k=int(os.environ['SLURM_ARRAY_TASK_ID'])
    if sys.argv[1]=='fit2026':fit2026(k)
    else:table(k)
