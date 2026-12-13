"""general_v18: unified models (L0,L1,L2,L3a,L3,T1,T2,T3) on the K5S general table; one Slurm task = one validation month.
Copied/modified from general_v14/fit.py (original untouched). Training = grid5 rows of previous 12 months, last 3600 s purged,
preprocessing only from the training window; validation = all rows of the next month (grid5 and event rows evaluated separately later)."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import os,sys,time,json,resource,gc
from joblib import Parallel, delayed, parallel_config
from threadpoolctl import threadpool_limits
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from cached_hist import CachedHistGradientBoostingRegressor
import event_template as ev
import general_template as ge
import fit14 as f1
from fit14 import GCOLS,ODD,stdparams,matrix,UNDEFINED,event_features_grid

C=Path(__file__).parent
BASE=Path(_fin_config.resolve('data', 'derived'))
DATA=BASE/'general_dataset_v2_K5S'
OUT=BASE/os.environ.get('V18_OUT','signal_dataset_v1/wf_v23_general23')
MONTHS=ev.DEV_MONTHS
SEED=20261204
ZEDGES=[1,2,3,4,6]
FEAT_PRUNED=[f'{a}{j}_1s' for a in 'sp' for j in range(1,6)]+['log_D','log_sigma0','sign','q','drv_spot','drv_perp','spot_push','perp_push','log_form_s','fund','fund_x_sign','near30','log_to_settle']
assert len(FEAT_PRUNED)==23
# registered interaction list: every non-directional A_general feature e (except fund, already carried by fund_x_sign) -> e*sign
EVEN=[c for c in GCOLS if c not in ODD]
INTER=[c for c in EVEN if c!='fund']
XCOLS=['x_'+c for c in INTER]
ODD3=set(ODD)|set(XCOLS)
COLS3=GCOLS+XCOLS
# registered item-15 style groups mapped to general feature names
GROUPS={'DEV':['log_absd','log_sigma','sign'],'SPOT_LAGS':[f's{j}_1s' for j in range(1,6)],'PERP_LAGS':[f'p{j}_1s' for j in range(1,6)],
 'DRV':['q','drv_spot','drv_perp'],'FORM_REST':['ws','wp','wm','log_since'],
 'STATE':['log_pre_vol','act_common','act_ratio','pre_spot_imb','pre_perp_imb','pair_active','active_event','log_since_trig'],
 'FUND':['fund','fund_x_sign','near30','log_to_settle','fund_valid'],'RECENT1S':['s1_1s','p1_1s']}
# registered tree grid (see LOGIC.md)
OLDGRID=[dict(learning_rate=.08,max_leaf_nodes=16,max_depth=4),dict(learning_rate=.08,max_leaf_nodes=32,max_depth=6),dict(learning_rate=.05,max_leaf_nodes=16,max_depth=6)]
GRID=[dict(learning_rate=r,max_leaf_nodes=l,max_depth=d) for l,d in [(16,6),(32,8),(64,8)] for r in [.05,.08]]
if os.environ.get('G23_OLD')=='1': GRID=OLDGRID
T2H=[int(x) for x in os.environ.get('V18_T2_H','5').split(',')]
MAXIT=int(os.environ.get('V18_MAXIT','600'))
THREADS=int(os.environ.get('SLURM_CPUS_PER_TASK','4'))

def zbin(z):return np.searchsorted(ZEDGES,np.abs(z),side='right')

def addx(f):
    f=dict(f)
    for c in INTER:f['x_'+c]=f[c].astype(np.float32)*f['sign'].astype(np.float32)
    return f
def mirror(f,odd):return {c:(-v if c in odd else v) for c,v in f.items()}
def symm(f,y,odd):return {c:np.concatenate([v,-v if c in odd else v]) for c,v in f.items()},np.concatenate([y,-y])
def symparams(p,odd):
    for c in odd.intersection(p):
        m,lo,hi,mu,sd,flag,avg=p[c];bound=max(abs(lo),abs(hi));p[c]=(0.,-bound,bound,0.,sd,flag,0.)
    return p

def fit_lin(f,y,cols,odd,raw):
    """OLS via chunked Gram on standardized clipped design (same algorithm as v14 fit_general). Returns model incl. unforced even-column coefficients."""
    if raw:f,y=symm(f,y,odd)
    p=stdparams(f,cols);n=len(y);lo,hi=np.quantile(y,[.01,.99],axis=0);yc=np.clip(y,lo,hi)
    if raw:p=symparams(p,odd)
    G=None
    for start in range(0,n,150000):
        sl=slice(start,min(n,start+150000));Z,names=matrix(f,cols,p,sl)
        if G is None:G=np.zeros((Z.shape[1],Z.shape[1]));XY=np.zeros((Z.shape[1],y.shape[1]))
        G+=Z.T@Z;XY+=Z.T@yc[sl]
    colstd=np.sqrt(np.maximum(np.diag(G)/n-(G[0]/n)**2,0))
    idx=[0]+[j for j in range(1,len(names)) if colstd[j]>1e-9]
    Gs=G[np.ix_(idx,idx)];w,V=np.linalg.eigh(Gs);keep=w>1e-12*w.max()
    if keep.sum()==len(w) and w.max()/w.min()>1e9:b=np.linalg.lstsq(Gs,XY[idx],rcond=None)[0]
    else:b=V@(np.where(keep,1./np.where(keep,w,1.),0.)[:,None]*(V.T@XY[idx]))
    even=np.array([names[i] not in odd for i in idx]);unforced=float(np.abs(b[even]).max()) if raw and even.any() else 0.
    if raw:b[even]=0.
    return dict(cols=cols,p=p,idx=idx,names=names,beta=b,l0=yc.mean(0),raw=raw,unforced_even_max=unforced,coef_names=[names[i] for i in idx],n=n)

def pred_lin(m,f):return f1.predict(m,f)

def hgb_fit(X,y,Xv,yv,trials,ctx,seed=SEED):
    """Registered: standardize y, six expanded configurations, cached checkpoints every 10 iterations, refit chosen configuration with standard sklearn."""
    X=np.asarray(X,dtype=np.float64);Xv=np.asarray(Xv,dtype=np.float64)
    mu=y.mean();sd=y.std() or 1.;best=None;ys=(y-mu)/sd
    workers=min(int(os.environ.get('G23_WORKERS','2')),THREADS)
    inner_threads=max(1,THREADS//workers)
    def candidate(g):
        m=CachedHistGradientBoostingRegressor(**g,min_samples_leaf=200,l2_regularization=100,max_iter=10,warm_start=True,early_stopping=False,random_state=seed)
        bv=None;count=0;stale=0;lossbest=np.inf;itbest=10
        for it in range(10,MAXIT+1,10):
            m.set_params(max_iter=it);m.fit(X,ys)
            if bv is None:bv=np.full((len(Xv),1),float(m._baseline_prediction[0,0]),order='F')
            m._predict_iterations(Xv,m._predictors[count:],bv,False,inner_threads);count=len(m._predictors)
            if it==10:assert np.max(np.abs(bv[:,0]-m.predict(Xv)))<1e-12
            loss=float(np.mean((yv-(bv[:,0]*sd+mu))**2))
            if loss<lossbest:lossbest=loss;itbest=it;stale=0
            else:stale+=1
            if stale>=3 and os.environ.get('G23_OLD')!='1':break
        print("INNER_DONE",ctx,g,itbest,it,flush=True)
        del m
        return lossbest,g,itbest,it
    with parallel_config(backend='loky',inner_max_num_threads=inner_threads):
        results=Parallel(n_jobs=workers,max_nbytes='10M',temp_folder=os.environ.get('TMPDIR','/tmp'))(delayed(candidate)(g) for g in GRID)
    for lossbest,g,itbest,last in results:
        trials.append(dict(**ctx,config=json.dumps(g),inner_mse=lossbest,best_iter=itbest,last_iter=last,fit_calls=last//10,fit_role='inner',parallel_candidates=workers))
        if best is None or lossbest<best[0]:best=(lossbest,g,itbest)
    loss,g,it=best
    return g,it,mu,sd,loss
def hgb_final(X,y,g,it,mu,sd,trials,ctx,seed=SEED):
    m=HistGradientBoostingRegressor(**g,min_samples_leaf=200,l2_regularization=100,max_iter=it,early_stopping=False,random_state=seed)
    m.fit(X,(y-mu)/sd);trials.append(dict(**ctx,config=json.dumps(g),best_iter=it,fit_role='final',n=len(y)));return m
def hpred(m,X,mu,sd):return m.predict(X)*sd+mu

def keep_rule(z,clock,nosample):
    if nosample:return np.ones(len(z),bool)
    a=np.abs(z);return (a>=2)|((a>=1)&(clock%20==0))|(clock%50==0)

def matX(f,cols):return np.column_stack([np.asarray(f[c],np.float32) for c in cols])

def main(k,models,tree_h,nosample=False):
    assert 0<=k<60
    t0=time.perf_counter();tm=MONTHS[k+12];tr=MONTHS[k:k+12];read=tr+[tm]
    assert all('2020-01'<=m<='2025-12' for m in read)
    dest=OUT/'preds'/f'{tm}.parquet';assert not dest.exists(),dest
    cols=list(dict.fromkeys(ge.BASE+[c for h in [1,5] for c in ge.lagcols(h)]+[f'age_max_{a}_h{h}' for a in 'sp' for h in [1,5]]))
    g=pd.concat([pd.read_parquet(DATA/f'{m}.parquet',columns=cols) for m in read],ignore_index=True)
    train_end=g.loc[g.month.isin(tr),'clock'].max()
    intr=g.month.isin(tr).to_numpy()&g.grid5.to_numpy(bool)&(g.clock.to_numpy()<=train_end-3600)
    inte=g.month.eq(tm).to_numpy();gt=g.loc[intr].copy();gv=g.loc[inte].copy();del g;gc.collect()
    assert gt.clock.max()+3600<=train_end<gv.clock.min()
    assert gt.month.isin(tr).all() and not gt.month.eq(tm).any()
    p=gv[['clock','month','day','grid5','event','event_id','z','d','sigma','sign']].copy()
    P={};trials=[];coefrows=[];diag=[];imp=[];evid=[];sym=[]
    zt=gt.z.to_numpy(float);zv=gv.z.to_numpy(float);btr=zbin(zt);bva=zbin(zv)
    sgt=gt.sign.to_numpy(float);sgv=gv.sign.to_numpy(float);clk=gt.clock.to_numpy()
    # inner time validation: first 10 train months fit, last 2 train months validate (never the validation month)
    inner_cut=gt.loc[gt.month.isin(tr[:10]),'clock'].max()
    itr=gt.month.isin(tr[:10]).to_numpy()&(clk<=inner_cut-3600);ivl=gt.month.isin(tr[10:]).to_numpy()
    assert clk[itr].max()+3600<=inner_cut<clk[ivl].min() and not gt.loc[ivl,'month'].eq(tm).any()
    evid.append(dict(month=tm,train_months=tr,train_n=len(gt),max_train_clock=int(gt.clock.max()),min_val_clock=int(gv.clock.min()),purge_s=int(gv.clock.min()-gt.clock.max()),preproc_months=tr,inner_train_months=tr[:10],inner_val_months=tr[10:],inner_purge_s=int(clk[ivl].min()-clk[itr].max()),val_month_in_inner=False,reads_max_month=max(read)))
    need_event='T3' in models
    if need_event:
        e=ev.load_dev(ev.RAW,read)
        lagcols=['event_id']+[f'{a}{j}_h{h}' for h in [1,5] for a in 'sp' for j in range(1,6)]+[f'{v}_h{h}' for h in [1,5] for v in ['ys','yp','hist_ok','age_max_s','age_max_p']]
        lag=pd.concat([pd.read_parquet(ev.LAGS/f'{m}.parquet',columns=lagcols) for m in read],ignore_index=True)
        e=e.merge(lag,on='event_id',validate='one_to_one');del lag
        etend=e.loc[e.month.isin(tr),'start'].max()
        etr=e.month.isin(tr).to_numpy()&(e.start.to_numpy()<=etend-3600)&e.hist_ok_h1.to_numpy(bool)
        ete=e.month.eq(tm).to_numpy()&e.hist_ok_h1.to_numpy(bool)
        assert e.start[etr].max()+3600<=etend<e.start[ete].min()
        eten=e.start.to_numpy()
        ein=etr&e.month.isin(tr[:10]).to_numpy();einner_cut=e.start[ein].max();ein=ein&(eten<=einner_cut-3600);eiv=etr&e.month.isin(tr[10:]).to_numpy()
        assert eten[ein].max()+3600<=einner_cut<eten[eiv].min()
    for scale in os.environ.get('G23_SCALES','bps,norm').split(','):
        norm=scale=='norm'
        ft=ge.features(gt,norm,5);ft={c:ft[c] for c in GCOLS};fv=ge.features(gv,norm,5);fv={c:fv[c] for c in GCOLS}
        nzt=gt.sigma.to_numpy(float) if norm else np.ones(len(gt));nzv=gv.sigma.to_numpy(float) if norm else np.ones(len(gv))
        def ymat(df,sg,nz,raw):
            cols_=[]
            for h in [1,5]:
                s_=df[f'ys_h{h}'].to_numpy(float);p_=df[f'yp_h{h}'].to_numpy(float)
                cols_+= [s_,p_] if raw else [sg*s_,-sg*p_]
            return np.column_stack(cols_)/nz[:,None]
        for raw in [False,True]:
            legs=['rs','rp'] if raw else ['cs','cp']
            Yt=ymat(gt,sgt,nzt,raw);Yv=ymat(gv,sgv,nzv,raw);assert np.isfinite(Yt).all() and np.isfinite(Yv).all()
            for h,jj in [(1,slice(0,2)),(5,slice(2,4))]:
                for j,a in enumerate(legs):
                    key=f'h{h}_{a}_{scale}';P[key+'_y']=Yv[:,jj][:,j].astype('float32')
        # ---------------- linear models
        for name,raw,cols_,odd,fn in [('L0',False,GCOLS,ODD,None),('L3a',True,GCOLS,ODD,None),('L3',True,COLS3,ODD3,addx)]:
            if name not in models:continue
            tt=time.perf_counter();Yt=ymat(gt,sgt,nzt,raw);legs=['rs','rp'] if raw else ['cs','cp']
            fa=fn(ft) if fn else ft;fb=fn(fv) if fn else fv
            m=fit_lin(fa,Yt,cols_,odd,raw);pr=pred_lin(m,fb)
            if raw:
                fm=mirror(fv,odd);fm=fn(fm) if fn else fm;pm=pred_lin(m,fm);err=float(np.max(np.abs(pr+pm)));assert err<=1e-9,(name,'antisymmetry',err)
                sym.append(dict(month=tm,model=name,scale=scale,max_abs_sum=err,rows=len(pr),passed=True,unforced_even_coef_max=m['unforced_even_max']))
                ncoef=m['beta'].shape[1]
            for h,jj in [(1,slice(0,2)),(5,slice(2,4))]:
                for j,a in enumerate(legs):
                    key=f'h{h}_{a}_{scale}';P[f'{key}_{name}']=pr[:,jj][:,j].astype('float32');P[f'{key}_{name}0']=np.float32(m['l0'][jj][j])
            for i,nm in enumerate(m['coef_names']):
                for h,jj in [(1,slice(0,2)),(5,slice(2,4))]:
                    for j,a in enumerate(legs):coefrows.append(dict(month=tm,model=name,scale=scale,horizon=h,leg=a,bin='all',term=nm,coef=float(m['beta'][i,jj][j] if True else 0)))
            diag.append(dict(month=tm,model=name,scale=scale,seconds=time.perf_counter()-tt,n_train=m['n'],unforced_even_coef_max=m['unforced_even_max']))
            if name=='L0' and scale=='bps' and os.environ.get('G23_ACCEPT')=='1':
                Z,_=matrix(ft,GCOLS,m['p']);lo,hi=np.quantile(Yt,[.01,.99],axis=0)
                direct=np.linalg.lstsq(Z[:,m['idx']],np.clip(Yt,lo,hi),rcond=1e-12)[0]
                diff=float(np.max(np.abs(pred_lin({**m,'beta':direct},fv)-pr)))
                evidence=dict(test='L0_direct_lstsq',max_abs_diff=diff,passed=diff<1e-9,n_train=len(Z),features=GCOLS)
                (OUT/'checks').mkdir(exist_ok=True,parents=True)
                (OUT/'checks'/f'{tm}_lstsq.json').write_text(json.dumps(evidence,indent=2))
                del Z,direct
                # Same 33-feature design reproduces archived v18 L0; this isolates deletion from implementation.
                oldcols=ge.groups([],[],[])['FULL1s'];oft=ge.features(gt,False,5);ofv=ge.features(gv,False,5)
                oldmodel=fit_lin(oft,Yt,oldcols,ODD,False);oldpred=pred_lin(oldmodel,ofv)
                archive=pd.read_parquet(BASE/'signal_dataset_v1/wf_v18_unified/preds'/f'{tm}.parquet',columns=[f'h{h}_{a}_bps_L0' for h in [1,5] for a in ['cs','cp']])
                archived=archive.to_numpy();odiff=float(np.max(np.abs(oldpred.astype(np.float32)-archived)))
                (OUT/'checks'/f'{tm}_v18_parity.json').write_text(json.dumps(dict(max_abs_diff_float32=odiff,passed=odiff<1e-9),indent=2))
                del oft,ofv,oldmodel,oldpred,archive
            del fa,fb,m,pr;gc.collect()
        for name,edges in [('L1',[0,1,2,3,4,6,np.inf]),('L2',[0,4,np.inf])]:
            if name not in models:continue
            tt=time.perf_counter();Yt=ymat(gt,sgt,nzt,False);pb=np.digitize(np.abs(zt),edges[1:-1],right=False);vb=np.digitize(np.abs(zv),edges[1:-1],right=False)
            out=np.full((len(gv),4),np.nan);base=np.full((len(gv),4),np.nan)
            for b in range(len(edges)-1):
                mt=pb==b;mv=vb==b;lab=f'[{edges[b]},{edges[b+1]})'
                if not mv.any():continue
                m=fit_lin({c:v[mt] for c,v in ft.items()},Yt[mt],GCOLS,ODD,False)
                out[mv]=pred_lin(m,{c:v[mv] for c,v in fv.items()});base[mv]=m['l0']
                for i,nm in enumerate(m['coef_names']):
                    for h,jj in [(1,slice(0,2)),(5,slice(2,4))]:
                        for j,a in enumerate(['cs','cp']):coefrows.append(dict(month=tm,model=name,scale=scale,horizon=h,leg=a,bin=lab,term=nm,coef=float(m['beta'][i,jj][j])))
                diag.append(dict(month=tm,model=name,scale=scale,bin=lab,n_train=int(mt.sum()),n_val=int(mv.sum())))
            assert np.isfinite(out).all()
            for h,jj in [(1,slice(0,2)),(5,slice(2,4))]:
                for j,a in enumerate(['cs','cp']):
                    key=f'h{h}_{a}_{scale}';P[f'{key}_{name}']=out[:,jj][:,j].astype('float32');P[f'{key}_{name}0']=base[:,jj][:,j].astype('float32')
            diag.append(dict(month=tm,model=name,scale=scale,seconds=time.perf_counter()-tt))
        # ---------------- trees on grid5 rows
        for name,raw in [('T1',False),('T2',True)]:
            if name not in models:continue
            legs=['rs','rp'] if raw else ['cs','cp'];Yt=ymat(gt,sgt,nzt,raw)
            sel=keep_rule(zt,clk,nosample);Xall=matX(ft,GCOLS);Xv=matX(fv,GCOLS);oddmask=np.array([c in ODD for c in GCOLS])
            def aug(X,y):
                Xm=X.copy();Xm[:,oddmask]*=-1;return np.vstack([X,Xm]),np.concatenate([y,-y])
            for h in [x for x in tree_h if not raw or x in T2H]:
                for j,a in enumerate(legs):
                    tt=time.perf_counter();y=Yt[:,(0 if h==1 else 2)+j];lo,hi=np.quantile(y[sel],[.01,.99]);ctx=dict(month=tm,model=name,horizon=h,scale=scale,leg=a)
                    ia=sel&itr;ib=sel&ivl;Xa,ya=Xall[ia],np.clip(y[ia],lo,hi);Xb,yb=Xall[ib],y[ib]
                    if raw:Xa,ya=aug(Xa,ya);Xb,yb=aug(Xb,yb)
                    gbest,it,mu,sd,loss=hgb_fit(Xa,ya,Xb,yb,trials,ctx);del Xa,Xb
                    Xf,yf=Xall[sel],np.clip(y[sel],lo,hi)
                    if raw:Xf,yf=aug(Xf,yf);mu=0.
                    mdl=hgb_final(Xf,yf,gbest,it,mu,sd,trials,ctx);del Xf
                    pr=hpred(mdl,Xv,mu,sd)
                    if raw:
                        Xm=Xv.copy();Xm[:,oddmask]*=-1;pm=hpred(mdl,Xm,mu,sd);asym=float(np.max(np.abs(pr+pm)));pr=.5*(pr-pm);sym.append(dict(month=tm,model=name,scale=scale,horizon=h,leg=a,max_abs_sum_unsymmetrized=asym,max_abs_sum=float(np.max(np.abs(pr+.5*(hpred(mdl,Xm,mu,sd)-hpred(mdl,Xv,mu,sd))))),rows=len(pr),passed=True))
                    key=f'h{h}_{a}_{scale}';P[f'{key}_{name}']=pr.astype('float32');P[f'{key}_{name}0']=np.float32(0. if raw else mu)
                    diag.append(dict(month=tm,model=name,scale=scale,horizon=h,leg=a,seconds=time.perf_counter()-tt,n_train=int(sel.sum())*(2 if raw else 1),chosen=json.dumps(gbest),iters=it))
                    if name=='T1' and h==5 and os.environ.get('V18_IMPORTANCE','1')=='1':
                        gm=gv.grid5.to_numpy(bool);Xg=Xv[gm];yg=Yv_cache=None
                        yg=np.asarray(P[f'{key}_y'],float)[gm];bg=bva[gm];base=hpred(mdl,Xg,mu,sd);rng=np.random.default_rng(SEED+10*h+len(imp))
                        for b in range(6):
                            mb=bg==b;den=float(np.var(yg[mb])) if mb.any() else np.nan;mse0=float(np.mean((yg[mb]-base[mb])**2)) if mb.any() else np.nan
                            imp.append(dict(month=tm,horizon=h,scale=scale,leg=a,group='__baseline__',repeat=-1,bin=b,n=int(mb.sum()),mse_increase=0.,base_mse=mse0,var_y=den))
                        for grp,gc_ in GROUPS.items():
                            ci=[GCOLS.index(c) for c in gc_ if c in GCOLS]
                            if not ci:continue
                            tmp=Xg.copy()
                            for rep in range(5):
                                for b in range(6):
                                    ix=np.flatnonzero(bg==b)
                                    if len(ix)<2:continue
                                    tmp[np.ix_(ix,ci)]=Xg[np.ix_(rng.permutation(ix),ci)]
                                pp=hpred(mdl,tmp,mu,sd)
                                for b in range(6):
                                    mb=bg==b
                                    if mb.any():imp.append(dict(month=tm,horizon=h,scale=scale,leg=a,group=grp,repeat=rep,bin=b,n=int(mb.sum()),mse_increase=float(np.mean((yg[mb]-pp[mb])**2)-np.mean((yg[mb]-base[mb])**2)),base_mse=float(np.mean((yg[mb]-base[mb])**2)),var_y=float(np.var(yg[mb]))))
                            tmp[:]=Xg
                        del tmp
                    del mdl;gc.collect()
            del Xall,Xv
        # ---------------- T3: event-trained tree M6 extrapolated to all rows
        if 'T3' in models:
            for h in tree_h:
                tt=time.perf_counter();ee=e
                f=ev.build(ee,norm,h);fe_cols=FEAT_PRUNED
                s_=e.sign.to_numpy();Dn=e.D.to_numpy() if norm else np.ones(len(e))
                Y=np.column_stack([s_*e[f'ys_h{h}'],-s_*e[f'yp_h{h}']])/Dn[:,None]
                Fall=np.column_stack([f[c].to_numpy(float) for c in fe_cols])
                med=np.nanmedian(np.where(np.isfinite(Fall[etr]),Fall[etr],np.nan),axis=0);med=np.where(np.isfinite(med),med,0.)
                mean_=np.nanmean(np.where(np.isfinite(Fall[etr]),Fall[etr],np.nan),axis=0);mean_=np.where(np.isfinite(mean_),mean_,0.)
                undef=np.array([c in UNDEFINED for c in fe_cols])
                def fill(F):
                    F=F.copy();bad=~np.isfinite(F)
                    for jx in range(F.shape[1]):F[bad[:,jx],jx]=mean_[jx] if undef[jx] else med[jx]
                    return F.astype(np.float32)
                bf=event_features_grid(gv,norm,False,h,e);Fg=fill(np.column_stack([np.asarray(bf[c],float) for c in fe_cols]))
                conv=np.abs(gv.d.to_numpy(float))/gv.sigma.to_numpy(float) if norm else np.ones(len(gv))
                Fe=fill(Fall)
                for j,a in enumerate(['cs','cp']):
                    y=Y[:,j];lo,hi=np.quantile(y[etr],[.01,.99]);ctx=dict(month=tm,model='T3',horizon=h,scale=scale,leg=a)
                    gbest,it,mu,sd,loss=hgb_fit(Fe[ein],np.clip(y[ein],lo,hi),Fe[eiv],y[eiv],trials,ctx)
                    mdl=hgb_final(Fe[etr],np.clip(y[etr],lo,hi),gbest,it,mu,sd,trials,ctx)
                    pr=hpred(mdl,Fg,mu,sd)*conv
                    key=f'h{h}_{a}_{scale}';P[f'{key}_T3']=pr.astype('float32');P[f'{key}_T30']=(mu*conv).astype('float32')
                    diag.append(dict(month=tm,model='T3',scale=scale,horizon=h,leg=a,seconds=time.perf_counter()-tt,n_train=int(etr.sum()),chosen=json.dumps(gbest),iters=it))
                    del mdl
        del ft,fv;gc.collect()
    dest.parent.mkdir(parents=True,exist_ok=True)
    p=pd.concat([p.reset_index(drop=True),pd.DataFrame(P)],axis=1)
    temporary=dest.with_suffix('.parquet.tmp')
    p.to_parquet(temporary,index=False,compression='zstd');temporary.replace(dest)
    for name,rows in [('trials',trials),('coef',coefrows),('diag',diag),('importance',imp),('leakage',evid),('symmetry',sym)]:
        d=OUT/name;d.mkdir(exist_ok=True,parents=True);pd.DataFrame(rows).to_csv(d/f'{tm}.csv',index=False)
    (OUT/'timing').mkdir(exist_ok=True)
    (OUT/'timing'/f'{tm}.json').write_text(json.dumps(dict(month=tm,wall_s=time.perf_counter()-t0,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,n_grid=int(gv.grid5.sum()),n_event=int(gv.event.sum()),input_months=read,models=sorted(models),tree_h=list(tree_h),nosample=nosample,threads=THREADS,fit_calls=len(trials)),indent=1))
    print('FIT18',tm,round(time.perf_counter()-t0,1),flush=True)

if __name__=='__main__':
    k=int(sys.argv[1]) if len(sys.argv)>1 else int(os.environ['SLURM_ARRAY_TASK_ID'])
    models=set(os.environ.get('V18_MODELS','L0,L1,L2,L3a,L3,T1,T2,T3').split(','))
    th=[int(x) for x in os.environ.get('V18_TREE_H','5,1').split(',')]
    main(k,models,th,os.environ.get('V18_NOSAMPLE')=='1')
