"""Monthly general FULL1s and frozen event FULL1s, causal K5S, original-row evaluation."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import os,sys,time,json,resource,gc
from pathlib import Path
import numpy as np
import pandas as pd
import event_template as ev
import general_template as ge
from precision import precision
from archive_check import compare as archive_compare

C=Path(__file__).parent
BASE=Path(_fin_config.resolve('data', 'derived'))
DATA=BASE/'general_dataset_v2_K5S'
OUT=BASE/'signal_dataset_v1/wf_v14_z_bins'
RES=_fin_config.RESULTS_DIR/'2026-12-03_general_z_bins'
MONTHS=ev.DEV_MONTHS
GCOLS=[f'{a}{j}_1s' for a in 'sp' for j in range(1,6)]+['log_absd','log_sigma','sign','q','drv_spot','drv_perp','ws','wp','log_since','fund','fund_x_sign','near30','log_to_settle']
assert len(GCOLS)==23
ECOLS=ev.layer_groups([])['FULL1s']
ODD=set(['sign','spot_push','perp_push','ws','wp','wm','fund_x_sign','pre_spot_imb','pre_perp_imb','form_spot_imb','form_perp_imb']+[f'{a}{j}_1s' for a in 'sp' for j in range(1,6)])
UNDEFINED=['gap','form_spot_imb','form_perp_imb','overlaps_prior_event','same_second_reversal','same_second_reentry']

def writejson(obj,path):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x') as f:json.dump(obj,f,ensure_ascii=False,indent=2,default=float)

def stdparams(f,cols):
    p={}
    for c in cols:
        v=np.asarray(f[c],float);fin=np.isfinite(v);m=np.median(v[fin]) if fin.any() else 0.
        vv=np.where(fin,v,m);lo,hi=np.quantile(vv,[.005,.995]);vv=np.clip(vv,lo,hi)
        p[c]=(m,lo,hi,vv.mean(),vv.std() or 1.,bool((~fin).any()) and c!='fund_valid',float(v[fin].mean()) if fin.any() else 0.)
    return p

def matrix(f,cols,p,sl=None,mean_fill=()):
    n=len(next(iter(f.values()))) if sl is None else sl.stop-sl.start
    arr=[np.ones(n)];names=['intercept']
    for c in cols:
        v=np.asarray(f[c] if sl is None else f[c][sl],float)
        m,lo,hi,mu,sd,flag,avg=p[c];miss=~np.isfinite(v)
        fill=avg if c in mean_fill else m
        arr.append((np.clip(np.where(miss,fill,v),lo,hi)-mu)/sd);names.append(c)
        if flag:arr.append(miss.astype(float));names.append('miss_'+c)
    return np.column_stack(arr),names

def symmetrical(f,y):
    return {c:np.concatenate([v,-v if c in ODD else v]) for c,v in f.items()},np.concatenate([y,-y])

def symmetric_params(p):
    # Enforce the exact identities of a mirrored training distribution, removing summation roundoff.
    for c in ODD.intersection(p):
        m,lo,hi,mu,sd,flag,avg=p[c];bound=max(abs(lo),abs(hi));p[c]=(0.,-bound,bound,0.,sd,flag,0.)
    return p

def fit_event(e,istr,iste,norm,raw,h):
    """Exact event v9 algorithm, including complete Gram layout and fallback."""
    ee=e.copy(deep=False)
    if raw and norm:ee=ee.assign(D=ee.sigma0)
    f=ev.build(ee,norm,h)
    ft={c:f[c].to_numpy(float)[istr] for c in ev.ALLCOLS}
    fe={c:f[c].to_numpy(float)[iste] for c in ev.ALLCOLS}
    nz=e.sigma0.to_numpy() if raw and norm else (e.D.to_numpy() if norm else 1.)
    if raw:y=np.column_stack([e[f'ys_h{h}'],e[f'yp_h{h}']])/np.asarray(nz).reshape(-1,1) if np.ndim(nz) else np.column_stack([e[f'ys_h{h}'],e[f'yp_h{h}']])
    else:y=np.column_stack([e.sign*e[f'ys_h{h}'],-e.sign*e[f'yp_h{h}']])/np.asarray(nz).reshape(-1,1) if np.ndim(nz) else np.column_stack([e.sign*e[f'ys_h{h}'],-e.sign*e[f'yp_h{h}']])
    yt=y[istr];ye=y[iste]
    if not raw and norm:
        # v9 includes diff as the third RHS; preserve the original BLAS layout.
        cs0=e.sign.to_numpy()*e[f'ys_h{h}'].to_numpy();cp0=-e.sign.to_numpy()*e[f'yp_h{h}'].to_numpy()
        yt=np.column_stack([yt,((cs0-cp0)/e.D.to_numpy())[istr]])
    if raw:ft,yt=symmetrical(ft,yt)
    p=stdparams(ft,ev.ALLCOLS)
    if raw:p=symmetric_params(p)
    Z,names=matrix(ft,ev.ALLCOLS,p);Ze,_=matrix(fe,ev.ALLCOLS,p)
    idxmap={n:i for i,n in enumerate(names)};colstd=Z.std(axis=0)
    selected=['intercept']
    for c in ECOLS:
        selected.append(c)
        if 'miss_'+c in idxmap:selected.append('miss_'+c)
    idx=[0]+[idxmap[n] for n in selected[1:] if colstd[idxmap[n]]>1e-12]
    ycl=[]
    for j in range(yt.shape[1]):
        lo,hi=np.quantile(yt[:,j],[.01,.99]);ycl.append(np.clip(yt[:,j],lo,hi))
    yc=np.column_stack(ycl)
    G=Z.T@Z;XY=Z.T@yc;Gs=G[np.ix_(idx,idx)]
    beta=[];exact_predictions=[]
    for j in range(2):
        b,_=ev.solve_gram(Gs,XY[idx,j])
        if b is None:b=np.linalg.lstsq(Z[:,idx],yc[:,j],rcond=None)[0]
        beta.append(b)
        exact_predictions.append(Ze[:,idx]@b)
    beta=np.column_stack(beta)
    if raw:
        beta[[names[i] not in ODD for i in idx]]=0.
    pred=Ze[:,idx]@beta if raw else np.column_stack(exact_predictions)
    # Symmetric normal equations imply exactly zero coefficients on all even columns.
    symerr=0.
    if raw:
        fn={c:-v if c in ODD else v for c,v in fe.items()}
        Zn,_=matrix(fn,ev.ALLCOLS,p)
        symerr=float(np.max(np.abs(pred+Zn[:,idx]@beta),initial=0))
        assert symerr<=1e-9,('event antisymmetry',symerr)
    model=dict(cols=ev.ALLCOLS,p=p,idx=idx,names=names,beta=beta,l0=yc.mean(0)[:2],norm=norm,raw=raw,symerr=symerr)
    return model,pred,ye

def fit_general(f,y,raw):
    if raw:f,y=symmetrical(f,y)
    p=stdparams(f,GCOLS);n=len(y);lo,hi=np.quantile(y,[.01,.99],axis=0);yc=np.clip(y,lo,hi)
    if raw:p=symmetric_params(p)
    G=None;XY=None
    for start in range(0,n,150000):
        sl=slice(start,min(n,start+150000));Z,names=matrix(f,GCOLS,p,sl)
        if G is None:G=np.zeros((Z.shape[1],Z.shape[1]));XY=np.zeros((Z.shape[1],y.shape[1]))
        G+=Z.T@Z;XY+=Z.T@yc[sl]
    colstd=np.sqrt(np.maximum(np.diag(G)/n-(G[0]/n)**2,0))
    idx=[0]+[j for j in range(1,len(names)) if colstd[j]>1e-9]
    Gs=G[np.ix_(idx,idx)];w,V=np.linalg.eigh(Gs);keep=w>1e-12*w.max()
    if keep.sum()==len(w) and w.max()/w.min()>1e9:b=np.linalg.lstsq(Gs,XY[idx],rcond=None)[0]
    else:b=V@(np.where(keep,1./np.where(keep,w,1.),0.)[:,None]*(V.T@XY[idx]))
    if raw:b[[names[i] not in ODD for i in idx]]=0.
    return dict(cols=GCOLS,p=p,idx=idx,names=names,beta=b,l0=yc.mean(0),raw=raw)

def predict(model,f,mean_fill=()):
    ans=[];n=len(next(iter(f.values())))
    for a in range(0,n,150000):
        Z,_=matrix(f,model['cols'],model['p'],slice(a,min(a+150000,n)),mean_fill)
        ans.append(Z[:,model['idx']]@model['beta'])
    return np.concatenate(ans)

def event_features_grid(g,norm,raw,h,e):
    """Use identical last-normal-anchor definitions where present; retain genuine undefined fields."""
    f=ge.features(g,False,h);nz=g.sigma.to_numpy(float) if raw and norm else (np.abs(g.d.to_numpy(float)) if norm else np.ones(len(g)))
    with np.errstate(divide='ignore',invalid='ignore'):
        out={'log_D':np.log(np.abs(g.d.to_numpy(float))),'log_sigma0':np.log(g.sigma.to_numpy(float)),'sign':g.sign.to_numpy(float)}
        for a in 'sp':
            for j in range(1,6):
                out[f'{a}{j}']=g[f'{a}{j}_h{h}'].to_numpy()*g.sign.to_numpy()/nz
                out[f'{a}{j}_1s']=g[f'{a}{j}_h1'].to_numpy()*g.sign.to_numpy()/nz
        out.update(q=f['q'].astype(float),drv_spot=f['drv_spot'].astype(float),drv_perp=f['drv_perp'].astype(float),spot_push=g.ws_push.to_numpy()/nz,perp_push=g.wp_push.to_numpy()/nz,log_form_s=np.log1p(g.since_anchor_s.to_numpy()))
    for c in ['log_pre_vol','act_common','act_ratio','pre_spot_imb','pre_perp_imb','pair_active','fund','fund_x_sign','near30','log_to_settle','fund_valid']:out[c]=f[c].astype(float)
    for c in UNDEFINED:out[c]=np.full(len(g),np.nan)
    for c in ['drv_spot','drv_perp']:
        out[c][~np.isfinite(out['q'])]=np.nan
    for a in ['ini','fol']:
        for j in range(1,6):out[f'{a}{j}']=np.where(out['q']>=.5,out[f'{"s" if a=="ini" else "p"}{j}_1s'],out[f'{"p" if a=="ini" else "s"}{j}_1s'])
    for a in 'sp':out[f'log_age_max_{a}']=np.log1p(g[f'age_max_{a}_h{h}'].to_numpy(float))
    # Event rows use their exact event definitions; this keeps common-event diagnostics faithful.
    eventrows=np.flatnonzero(g.event.to_numpy(bool))
    if len(eventrows):
        ee=e.set_index('event_id').loc[g.event_id.iloc[eventrows]].reset_index()
        if raw and norm:ee=ee.assign(D=ee.sigma0)
        exact=ev.build(ee,norm,h)
        for c in out:out[c][eventrows]=exact[c].to_numpy(float)
    return out

def main(k):
    assert 0<=k<60
    t0=time.perf_counter();tm=MONTHS[k+12];tr=MONTHS[k:k+12];read=tr+[tm]
    assert all('2020-01'<=m<='2025-12' for m in read)
    dest=OUT/'preds'/f'{tm}.parquet';assert not dest.exists()
    cols=list(dict.fromkeys(ge.BASE+[c for h in [1,5] for c in ge.lagcols(h)]+[f'age_max_{a}_h{h}' for a in 'sp' for h in [1,5]]))
    g=pd.concat([pd.read_parquet(DATA/f'{m}.parquet',columns=cols) for m in read],ignore_index=True)
    train_end=g.loc[g.month.isin(tr),'clock'].max()
    intr=g.month.isin(tr).to_numpy()&g.grid5.to_numpy(bool)&(g.clock.to_numpy()<=train_end-3600)
    inte=g.month.eq(tm).to_numpy();gt=g.loc[intr].copy();gv=g.loc[inte].copy();del g;gc.collect()
    assert gt.clock.max()+3600<=train_end<gv.clock.min()
    e=ev.load_dev(ev.RAW,read)
    lagcols=['event_id']+[f'{a}{j}_h{h}' for h in [1,5] for a in 'sp' for j in range(1,6)]+[f'{v}_h{h}' for h in [1,5] for v in ['ys','yp','hist_ok','age_max_s','age_max_p']]
    lag=pd.concat([pd.read_parquet(ev.LAGS/f'{m}.parquet',columns=lagcols) for m in read],ignore_index=True)
    e=e.merge(lag,on='event_id',validate='one_to_one');del lag
    etend=e.loc[e.month.isin(tr),'start'].max()
    etr=e.month.isin(tr).to_numpy()&(e.start.to_numpy()<=etend-3600)&e.hist_ok_h1.to_numpy(bool)
    ete=e.month.eq(tm).to_numpy()&e.hist_ok_h1.to_numpy(bool)
    # The v9 reference h1/h5 share all calendar-valid events in this data.
    assert e.start[etr].max()+3600<=etend<e.start[ete].min()
    p=gv[['clock','month','day','grid5','event','event_id','z','d','sigma','sign']].copy()
    missing=[];parity=[];sym=[];train=[];acache={};archive_rows=[]
    for h in [1,5]:
        for norm in [False,True]:
            scale='norm' if norm else 'bps'
            ft=ge.features(gt,norm,h);fv=ge.features(gv,norm,h)
            ft={c:ft[c] for c in GCOLS};fv={c:fv[c] for c in GCOLS}
            for raw in [False,True]:
                family='raw' if raw else 'repair';legs=['rs','rp'] if raw else ['cs','cp']
                yt=np.column_stack([gt[f'ys_h{h}'],gt[f'yp_h{h}']]);yv=np.column_stack([gv[f'ys_h{h}'],gv[f'yp_h{h}']])
                if not raw:yt*=gt.sign.to_numpy()[:,None]*np.array([1.,-1.]);yv*=gv.sign.to_numpy()[:,None]*np.array([1.,-1.])
                if norm:yt/=gt.sigma.to_numpy()[:,None];yv/=gv.sigma.to_numpy()[:,None]
                if h==1:
                    y5=np.column_stack([gt['ys_h5'],gt['yp_h5']])
                    if not raw:y5*=gt.sign.to_numpy()[:,None]*np.array([1.,-1.])
                    if norm:y5/=gt.sigma.to_numpy()[:,None]
                    acache[(norm,raw)]=fit_general(ft,np.column_stack([yt,y5]),raw)
                fullam=acache[(norm,raw)];jj=slice(0,2) if h==1 else slice(2,4)
                am={**fullam,'beta':fullam['beta'][:,jj],'l0':fullam['l0'][jj]};ap=predict(am,fv)
                if raw:
                    an=predict(am,{c:-v if c in ODD else v for c,v in fv.items()});err=float(np.max(np.abs(ap+an),initial=0));assert err<=1e-9,('general antisymmetry',err);sym.append(dict(model='general',horizon=h,scale=scale,max_abs_sum=err,passed=True))
                bm,btest,bytest=fit_event(e,etr,ete,norm,raw,h)
                if not raw:
                    ref=pd.read_parquet(ev.OUT.parent/'wf_v9_K5S_roll/tasks'/f'{tm}_h{h}_main_preds.parquet',columns=['event_id']+[f'Y_{a}_{scale}_FULL1s' for a in legs])
                    ids=e.loc[ete,'event_id'].to_numpy();assert np.array_equal(ids,ref.event_id)
                    coef=pd.read_csv(ev.OUT.parent/'wf_v9_K5S_roll/tasks'/f'{tm}_h{h}_coef.csv',float_precision='round_trip')
                    ef=ev.build(e,norm,h);ef={c:ef[c].to_numpy(float)[ete] for c in ev.ALLCOLS};ez,_=matrix(ef,ev.ALLCOLS,bm['p']);ez=ez[:,bm['idx']];enames=[bm['names'][i] for i in bm['idx']]
                    archive_beta=[]
                    for j,a in enumerate(legs):
                        bh=coef.loc[coef.target.eq(f'Y_{a}_{scale}')&coef.layer.eq('FULL1s')].set_index('term').coef.reindex(enames).to_numpy()
                        archive_beta.append(bh)
                        check=precision(btest[:,j],ref[f'Y_{a}_{scale}_FULL1s'].to_numpy(),ez@bh)
                        parity.append(dict(month=tm,horizon=h,leg=a,scale=scale,n=len(ref),**check))
                        if not check['passed']:
                            fail=OUT/'parity_failures';fail.mkdir(exist_ok=True)
                            writejson(parity,fail/f'{tm}_{h}_{a}_{scale}_{os.environ.get("SLURM_JOB_ID","manual")}.json')
                        # Coordinator approved retaining FAIL and continuing unchanged predictions.
                    archive_test=np.column_stack([ez@b for b in archive_beta]);archive_model={**bm,'beta':np.column_stack(archive_beta)}
                    del ef,ez
                else:sym.append(dict(model='event',horizon=h,scale=scale,max_abs_sum=bm['symerr'],passed=True))
                bf=event_features_grid(gv,norm,raw,h,e)
                bp=predict(bm,bf,UNDEFINED)
                # Genuine events retain original median filling and original normalizer.
                lookup={eid:i for i,eid in enumerate(e.loc[ete,'event_id'])};vi=np.flatnonzero(gv.event.to_numpy(bool));ei=np.array([lookup[x] for x in gv.event_id.iloc[vi]])
                bp[vi]=btest[ei]
                conversion=np.abs(gv.d.to_numpy())/gv.sigma.to_numpy() if norm and not raw else np.ones(len(gv))
                bp*=conversion[:,None];bl0=bm['l0'][None,:]*conversion[:,None]
                if not raw:
                    archp=predict(archive_model,bf,UNDEFINED);archp[vi]=archive_test[ei];archp*=conversion[:,None]
                    archive_rows+=archive_compare(gv,yv,bp,archp,tm,h,scale)
                    del archp,archive_model,archive_test
                for j,a in enumerate(legs):
                    key=f'h{h}_{a}_{scale}'
                    p[key+'_y']=yv[:,j].astype('float32');p[key+'_A']=ap[:,j].astype('float32');p[key+'_B']=bp[:,j].astype('float32');p[key+'_A0']=np.float32(am['l0'][j]);p[key+'_B0']=bl0[:,j].astype('float32')
                for c in ECOLS:
                    for subset,mask in [('grid5',gv.grid5.to_numpy(bool)),('event',gv.event.to_numpy(bool))]:
                        missing.append(dict(month=tm,horizon=h,scale=scale,family=family,model='event_down',feature=c,subset=subset,n=int(mask.sum()),missing_n=int((~np.isfinite(bf[c][mask])).sum()),missing_share=float((~np.isfinite(bf[c][mask])).mean()),undefined=c in UNDEFINED,training_missing_indicator=bool(bm['p'][c][5]),new_indicator_coefficient_zero=not bm['p'][c][5]))
                train.append(dict(month=tm,horizon=h,scale=scale,family=family,general_train=len(gt),event_train=int(etr.sum()),general_max_train_clock=int(gt.clock.max()),event_max_train_clock=int(e.start[etr].max()),validation_min_clock=int(gv.clock.min()),purge=3600,passed=True))
                del bm,bf,am
            del ft,fv;gc.collect()
    dest.parent.mkdir(parents=True,exist_ok=True);p.to_parquet(dest,index=False,compression='zstd')
    for name,rows in [('missing',missing),('parity',parity),('symmetry',sym),('train',train),('archive_comparison',archive_rows)]:
        d=OUT/name;d.mkdir(exist_ok=True);pd.DataFrame(rows).to_csv(d/f'{tm}.csv',index=False)
    writejson(dict(month=tm,wall_s=time.perf_counter()-t0,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,n_grid=int(gv.grid5.sum()),n_event=int(gv.event.sum()),input_months=read,no_2026=True),OUT/'timing'/f'{tm}.json')
    print('FIT',tm,time.perf_counter()-t0,flush=True)

if __name__=='__main__':main(int(sys.argv[1]) if len(sys.argv)>1 else int(os.environ['SLURM_ARRAY_TASK_ID']))
