# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import analytic as _parity
from common_ref import *
import resource

def spline(v,k):
    """Harrell restricted cubic spline: linear term already in O23."""
    k=np.asarray(k); assert np.all(np.diff(k)>0),k
    pos=lambda t:np.maximum(v-t,0)**3
    return np.column_stack([(pos(t)-pos(k[-2])*(k[-1]-t)/(k[-1]-k[-2])+pos(k[-1])*(k[-2]-t)/(k[-1]-k[-2]))/(k[-1]-k[0])**2 for t in k[:2]])

def month(k):
    tm=MONTHS[k]; dest=WORK/'predictions'/f'{tm}.parquet'
    if dest.exists():
        print('EXISTING_COMPLETED',tm,flush=True);return
    t=time.time(); months=f.DEV_MONTHS[k:12+k]
    e=f.load(months+[tm],'ref1_'+tm);tr=f.trainmask(e,months);te=(e.month==tm).to_numpy()
    itr=f.trainmask(e,months[:10]);iv=e.month.isin(months[10:]).to_numpy()
    assert e.start[tr].max()+3600<=e.start[te].min()
    assert e.start[itr].max()+3600<=e.start[iv].min()
    ref=pd.read_parquet(SRC/'tasks'/f'{tm}_h5_trees.parquet')
    assert ref.event_id.tolist()==e.loc[te,'event_id'].tolist()
    out=ref[['event_id','month','day','start','sign','driver','D']].copy();tg=f.targets(e,5);audit=[]
    for scale in ['bps','norm']:
        X=f.build(e,scale=='norm',1)[f.FULL];p=f.Prep().fit(X,tr)
        A=p.transform(X,tr);B=p.transform(X,te);ix=p.indices(f.FULL,A)
        cix={c:p.names.index(c) for c in f.FULL}
        ia=[];ib=[];inter=[]
        for drv in ['drv_spot','drv_perp']:
            # The indicator itself is 0/1, while continuous covariates use Prep.
            for c in CONT:
                ia.append(X[drv].to_numpy()[tr]*A[:,cix[c]])
                ib.append(X[drv].to_numpy()[te]*B[:,cix[c]])
                inter.append(drv+':'+c)
        sa=[];sb=[];knots={}
        for c in ['log_D','log_sigma0']:
            # Quantiles in the training-window, imputed/winsorized covariate.
            v=A[:,cix[c]];w=B[:,cix[c]];knots[c]=np.quantile(v,[.1,.35,.65,.9]).tolist()
            sa.append(spline(v,knots[c]));sb.append(spline(w,knots[c]))
        IA=np.column_stack(ia);IB=np.column_stack(ib);SA=np.column_stack(sa);SB=np.column_stack(sb)
        specs={}
        for name,cols in [('dev_only',f.GROUPS['DEV']),('ret_only',f.GROUPS['SPOT_LAGS']+f.GROUPS['PERP_LAGS']),('dev_ret',f.GROUPS['DEV']+f.GROUPS['SPOT_LAGS']+f.GROUPS['PERP_LAGS']),('O23',f.FULL)]:
            j=p.indices(cols,A);specs[name]=(A[:,j],B[:,j])
        specs['ols_inter']=(np.column_stack([A[:,ix],IA]),np.column_stack([B[:,ix],IB]))
        specs['ols_spline']=(np.column_stack([A[:,ix],SA]),np.column_stack([B[:,ix],SB]))
        specs['ols_inter_spline']=(np.column_stack([A[:,ix],IA,SA]),np.column_stack([B[:,ix],IB,SB]))
        errs={}
        for leg in ['cs','cp']:
            target=f'Y_{leg}_{scale}';y=tg[target];out[target+'_actual']=y[te]
            assert _parity.matches(ref[target+'_actual'].to_numpy(),np.asarray(out[target+'_actual']))
            out[target+'__naive_D']=out.D.to_numpy()/2 if scale=='bps' else .5
            for name,(a,b) in specs.items():
                pred,_=f.ols(a,f.clipy(y[tr]),b)
                out[target+'__'+name]=pred
                if name=='O23':
                    err=float(abs(pred-ref[target+'__frozen__O23']).max());errs[leg]=err
                    assert err<1e-9,(tm,scale,leg,err)
                    out[target+'__O23']=ref[target+'__frozen__O23'].to_numpy()
            out[target+'__T23']=ref[target+'__frozen__T23'].to_numpy()
        audit.append(dict(month=tm,scale=scale,n_prediction=len(out),n_O23=len(ref),event_ids_equal=True,n_train=int(tr.sum()),n_inner_train=int(itr.sum()),n_inner_validation=int(iv.sum()),training_months=months,inner_training_months=months[:10],inner_validation_months=months[10:],outer_purge_s=int(e.start[te].min()-e.start[tr].max()),inner_purge_s=int(e.start[iv].min()-e.start[itr].max()),O23_max_errors=errs,interactions=inter,design_columns={n:a.shape[1] for n,(a,b) in specs.items()},prep_names=p.names,spline_knots_standardized=knots))
    out.to_parquet(dest,index=False)
    save(audit,WORK/'checks'/f'fit_{tm}.json')
    save(dict(month=tm,seconds=time.time()-t,maxrss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,job=os.environ['SLURM_JOB_ID']),WORK/'timing'/f'fit_{tm}.json')
    print('FIT',tm,len(out),time.time()-t,flush=True)

if __name__=='__main__':
    assert_job();mode=sys.argv[1]
    if mode=='month':
        if len(sys.argv)!=3 or sys.argv[2] not in MONTHS:raise ValueError('month requires a validation month from 2021-01 through 2025-12')
        ks=[MONTHS.index(sys.argv[2])]
    else:ks=[0,59] if mode=='pilot' else list(range(int(os.environ['SLURM_ARRAY_TASK_ID']),60,8))
    for k in ks:month(k)
