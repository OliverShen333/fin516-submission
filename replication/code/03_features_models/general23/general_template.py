"""Walk-forward for the general (all-seconds) table, Part B of protocol signal_wf_v3. One Slurm array task = one validation month, all five horizons.
Training rows: grid5 seconds (every 5th calendar second, eligible, targets valid) of the previous 12 months, last 3600 s purged. Validation sets: grid (all grid5 rows of the month),
|z| tiers of the grid, and event trigger rows. Estimation uses chunked Gram matrices (X'X, X'Y for clipped and raw targets); in-sample R2 and IC come from Gram identities.
Targets use sign(d_t) and the normaliser sigma_t (CS/sigma, CP/sigma, (CS-CP)/sigma) and bps versions."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import os,sys,time,json,resource,numpy as np,pandas as pd
from pathlib import Path
sys.path.insert(0,_fin_config.resolve('legacy', 'scripts'))
from signal_io import DEV_MONTHS
ROOT=Path(_fin_config.resolve('data', 'derived'));GEN=ROOT/'general_dataset_v1';OUT=ROOT/os.environ.get('GWF_OUT','general_wf_v1');OUT.mkdir(exist_ok=True)
H=[1,5,10,30,60];CH=400000
BASE=['clock','month','grid5','event','event_id','day','sign','sigma','d','z','pre_vol_bps','pair_active','pre_spot_quote_per_second','pre_perp_quote_per_second','pre_spot_imbalance','pre_perp_imbalance','since_anchor_s','ws_push','wp_push','wm_push','active_event','since_trigger_s','funding_valid','funding_bps','to_settlement_s']
def lagcols(h):return [f'{a}{k}_h{h}' for a in 'sp' for k in range(1,6)]+[f'ys_h{h}',f'yp_h{h}',f'fut_ok_h{h}']
ONLY=set(os.environ['GWF_LAYERS'].split(',')) if os.environ.get('GWF_LAYERS') else None
F_DEV=['log_absd','log_sigma','sign'];F_B1=[f'{a}{k}_1s' for a in 'sp' for k in range(1,6)];F_BH=[f'{a}{k}_h' for a in 'sp' for k in range(1,6)];F_ROLE=[f'ini{k}' for k in range(1,6)]+[f'fol{k}' for k in range(1,6)]
F_DRV=['q','drv_spot','drv_perp'];F_FORM=F_DRV+['ws','wp','wm','log_since'];F_STATE=['log_pre_vol','act_common','act_ratio','pre_spot_imb','pre_perp_imb','pair_active','active_event','log_since_trig'];F_FUND=['fund','fund_x_sign','near30','log_to_settle','fund_valid']
ALLF=F_DEV+F_B1+F_BH+F_ROLE+F_FORM+F_STATE+F_FUND
ZB=[f'zb{j}' for j in range(1,6)];ZI=[f'zi{j}_{c}' for j in range(1,6) for c in F_B1]
def groups(own1s,oth1s,ownh):
    return {'DEV':F_DEV,'DRV':F_DRV,'DEV_DRV':F_DEV+F_DRV,'B_own':ownh,'B':F_BH,'B1s_own':own1s,'B1s_oth':oth1s,'B1s':F_B1,'B1s_ini':F_ROLE[:5],'B1s_fol':F_ROLE[5:],'B_role':F_ROLE,
     'B1s_DEV':F_B1+F_DEV,'B1s_DRV':F_B1+F_DRV,'B1s_DEV_DRV':F_B1+F_DEV+F_DRV,'B1s_DEV_FORM':F_B1+F_DEV+F_FORM,'B1s_DEV_FORM_STATE':F_B1+F_DEV+F_FORM+F_STATE,'FULL1s':F_B1+F_DEV+F_FORM+F_STATE+F_FUND,
     'FULL1s_Z':F_B1+F_DEV+F_FORM+F_STATE+F_FUND+ZB+ZI,'FULL_role':F_ROLE+F_DEV+F_FORM+F_STATE+F_FUND}
LAYERS=['DEV','DRV','DEV_DRV','B_own','B','B1s_own','B1s_oth','B1s','B1s_ini','B1s_fol','B_role','B1s_DEV','B1s_DRV','B1s_DEV_DRV','B1s_DEV_FORM','B1s_DEV_FORM_STATE','FULL1s','FULL1s_Z','FULL_role']
EVENT_LAYERS={'B1s','FULL1s','FULL1s_Z','FULL_role'};QUINT_LAYERS={'B1s','FULL1s','FULL1s_Z'}
def features(e,norm,h):
    nz=e.sigma.to_numpy() if norm else 1.;sg=e.sign.to_numpy().astype(float);f={}
    f['log_absd']=np.log(np.maximum(np.abs(e.d.to_numpy()),.01));f['log_sigma']=np.log(e.sigma.to_numpy());f['sign']=sg
    for k in range(1,6):
        f[f's{k}_1s']=e[f's{k}_h1'].to_numpy()*sg/nz;f[f'p{k}_1s']=e[f'p{k}_h1'].to_numpy()*sg/nz
        f[f's{k}_h']=e[f's{k}_h{h}'].to_numpy()*sg/nz;f[f'p{k}_h']=e[f'p{k}_h{h}'].to_numpy()*sg/nz
    ws=np.clip(e.ws_push.to_numpy(float),0,None);wp=np.clip(e.wp_push.to_numpy(float),0,None);den=ws+wp;q=np.where(den>0,ws/np.where(den>0,den,1),np.nan)
    f['q']=q;f['drv_spot']=(q>=2/3).astype(float);f['drv_perp']=(q<=1/3).astype(float);f['ws']=e.ws_push.to_numpy()/nz;f['wp']=e.wp_push.to_numpy()/nz;f['wm']=e.wm_push.to_numpy()/nz;f['log_since']=np.log1p(e.since_anchor_s.to_numpy(float))
    sq=np.log1p(e.pre_spot_quote_per_second.to_numpy(float));pq=np.log1p(e.pre_perp_quote_per_second.to_numpy(float))
    f['log_pre_vol']=np.log1p(e.pre_vol_bps.to_numpy(float));f['act_common']=.5*(sq+pq);f['act_ratio']=pq-sq;f['pre_spot_imb']=e.pre_spot_imbalance.to_numpy(float);f['pre_perp_imb']=e.pre_perp_imbalance.to_numpy(float);f['pair_active']=e.pair_active.to_numpy(float)
    f['active_event']=e.active_event.to_numpy(float);f['log_since_trig']=np.log1p(np.nan_to_num(e.since_trigger_s.to_numpy(float),nan=0.))
    fv=e.funding_valid.to_numpy(bool);fb=np.where(fv,e.funding_bps.to_numpy(float),np.nan);f['fund']=fb;f['fund_x_sign']=fb*sg;f['near30']=(e.to_settlement_s.to_numpy(float)<=1800).astype(float);f['log_to_settle']=np.log1p(e.to_settlement_s.to_numpy(float));f['fund_valid']=fv.astype(float)
    spotled=np.where(np.isfinite(q),q,0.)>=.5
    for k in range(1,6):f[f'ini{k}']=np.where(spotled,f[f's{k}_1s'],f[f'p{k}_1s']);f[f'fol{k}']=np.where(spotled,f[f'p{k}_1s'],f[f's{k}_1s'])
    return {k:np.asarray(v,dtype=np.float32) for k,v in f.items()}
def zbin(e):return np.searchsorted(np.array([1.,2.,3.,4.,6.]),np.abs(e.z.to_numpy(float)),side='right')
class Std:
    def __init__(s,f):
        s.p={}
        for c in ALLF:
            v=f[c].astype(np.float64);fin=np.isfinite(v);m=np.median(v[fin]) if fin.any() else 0.;vv=np.where(fin,v,m);a,b=np.quantile(vv,[.005,.995]);vv=np.clip(vv,a,b);s.p[c]=(m,a,b,vv.mean(),vv.std() or 1.,bool((~fin).any()) and c!='fund_valid')
        s.names=['intercept'];
        for c in ALLF:
            s.names.append(c)
            if s.p[c][5]:s.names.append('miss_'+c)
        s.names+=ZB+ZI;s.idx={n:i for i,n in enumerate(s.names)}
    def Z(s,f,zb,sl):
        n=sl.stop-sl.start;cols=[np.ones(n)];std={}
        for c in ALLF:
            m,a,b,mu,sd,flag=s.p[c];v=f[c][sl].astype(np.float64);miss=~np.isfinite(v);zz=(np.clip(np.where(miss,m,v),a,b)-mu)/sd;std[c]=zz;cols.append(zz)
            if flag:cols.append(miss.astype(float))
        zbs=zb[sl];cols+=[(zbs==j).astype(float) for j in range(1,6)]
        for j in range(1,6):
            d=(zbs==j).astype(float)
            for c in F_B1:cols.append(d*std[c])
        return np.column_stack(cols)
def main():
    k=int(sys.argv[1]) if len(sys.argv)>1 and sys.argv[1]!='task' else int(os.environ['SLURM_ARRAY_TASK_ID'])
    tm=DEV_MONTHS[12+k];tr=DEV_MONTHS[k:k+12];T={'per_horizon':{}};t0=time.perf_counter()
    cols=BASE+[c for h in H for c in lagcols(h)]
    e=pd.concat([pd.read_parquet(GEN/f'{m}.parquet',columns=cols) for m in tr+[tm]],ignore_index=True);T['read']=time.perf_counter()-t0
    clock=e.clock.to_numpy();inte_all=(e.month==tm).to_numpy();intr_all=e.month.isin(tr).to_numpy();train_end=clock[intr_all].max();grid=e.grid5.to_numpy(bool);ev=e.event.to_numpy(bool);sg=e.sign.to_numpy().astype(float)
    d=OUT/'tasks';d.mkdir(exist_ok=True);(OUT/'timing').mkdir(exist_ok=True)
    mrows=[];drows=[];qrows=[];crows=[]
    for h in H:
        th=time.perf_counter();fut=e[f'fut_ok_h{h}'].to_numpy(bool)
        istr=intr_all&grid&fut&(clock<=train_end-3600);iste=inte_all&fut&(grid|ev)
        sub_tr=e[istr];sub_te=e[iste];ntr=len(sub_tr);nte=len(sub_te)
        sgt=sub_tr.sign.to_numpy().astype(float);sge=sub_te.sign.to_numpy().astype(float)
        zb_te=zbin(sub_te);zb_tr=zbin(sub_tr);absz=np.abs(sub_te.z.to_numpy(float))
        subsets={'grid_all':sub_te.grid5.to_numpy(bool)}
        subsets['grid_z_lt2']=subsets['grid_all']&(absz<2);subsets['grid_z_2_4']=subsets['grid_all']&(absz>=2)&(absz<4);subsets['grid_z_ge4']=subsets['grid_all']&(absz>=4);subsets['event_all']=sub_te.event.to_numpy(bool)
        dayidx=pd.factorize(sub_te.day)[0];ndays=dayidx.max()+1;daylab=pd.factorize(sub_te.day)[1]
        for norm in [True,False]:
            f_tr=features(sub_tr,norm,h);f_te=features(sub_te,norm,h);st=Std(f_tr);P=len(st.names)
            sig_tr=sub_tr.sigma.to_numpy();sig_te=sub_te.sigma.to_numpy()
            CSt=sgt*sub_tr[f'ys_h{h}'].to_numpy();CPt=-sgt*sub_tr[f'yp_h{h}'].to_numpy();CSe=sge*sub_te[f'ys_h{h}'].to_numpy();CPe=-sge*sub_te[f'yp_h{h}'].to_numpy()
            if norm:tg={'Y_cs_norm':(CSt/sig_tr,CSe/sig_te),'Y_cp_norm':(CPt/sig_tr,CPe/sig_te),'Y_diff_norm':((CSt-CPt)/sig_tr,(CSe-CPe)/sig_te)}
            else:tg={'Y_cs_bps':(CSt,CSe),'Y_cp_bps':(CPt,CPe)}
            tn=list(tg);Yraw=np.column_stack([tg[t][0] for t in tn]);lo,hi=np.quantile(Yraw,[.01,.99],axis=0);Yc=np.clip(Yraw,lo,hi);mu0=Yc.mean(0);Yte=np.column_stack([tg[t][1] for t in tn])
            G=np.zeros((P,P));XY=np.zeros((P,len(tn)));XYr=np.zeros((P,len(tn)));tg0=time.perf_counter()
            for a in range(0,ntr,CH):
                sl=slice(a,min(a+CH,ntr));Zc=st.Z(f_tr,zb_tr,sl);G+=Zc.T@Zc;XY+=Zc.T@Yc[sl];XYr+=Zc.T@Yraw[sl]
            th_gram=time.perf_counter()-tg0;syr=Yraw.sum(0);syyr=(Yraw**2).sum(0)
            Zte=st.Z(f_te,zb_te,slice(0,nte));colstd=np.sqrt(np.maximum(np.diag(G)/ntr-(G[0]/ntr)**2,0))
            for layer in LAYERS:
                if ONLY is not None and layer not in ONLY:continue
                if h==1 and layer in('B','B_own'):continue
                for j,t in enumerate(tn):
                    own1s=F_B1[:5] if t.startswith('Y_cs') else (F_B1[5:] if t.startswith('Y_cp') else []);oth1s=F_B1[5:] if t.startswith('Y_cs') else (F_B1[:5] if t.startswith('Y_cp') else []);ownh=F_BH[:5] if t.startswith('Y_cs') else (F_BH[5:] if t.startswith('Y_cp') else [])
                    if layer in('B1s_own','B1s_oth','B_own') and not own1s:continue
                    cl=groups(own1s,oth1s,ownh)[layer];sel=['intercept']
                    for c in cl:
                        sel.append(c)
                        if 'miss_'+c in st.idx:sel.append('miss_'+c)
                    idx=[0]+[st.idx[n] for n in sel[1:] if colstd[st.idx[n]]>1e-9];nm=[st.names[i] for i in idx];Gs=G[np.ix_(idx,idx)]
                    w,V=np.linalg.eigh(Gs);cut=1e-12*w.max();keep=w>cut
                    if keep.sum()==len(w) and w.max()/w.min()>1e9:beta=np.linalg.lstsq(Gs,XY[idx,j],rcond=None)[0]
                    else:beta=V@(np.where(keep,1./np.where(keep,w,1.),0.)*(V.T@XY[idx,j]))
                    gb=G[idx,0]@beta;bGb=beta@Gs@beta;bxy=beta@XYr[idx,j];n=float(ntr)
                    sse_in=syyr[j]-2*bxy+bGb;sst_in=syyr[j]-syr[j]**2/n;r2in=1-sse_in/sst_in;cov=bxy-gb*syr[j]/n;ic_in=cov/np.sqrt(max(bGb-gb**2/n,1e-300)*max(syyr[j]-syr[j]**2/n,1e-300))
                    yh=Zte[:,idx]@beta;y=Yte[:,j];res=y-yh;r0=y-mu0[j]
                    for sname,mk in subsets.items():
                        if not mk.any():continue
                        yy=y[mk];pp=yh[mk]
                        mrows.append(dict(horizon=h,target=t,layer=layer,subset=sname,n=int(mk.sum()),sy=yy.sum(),syy=(yy**2).sum(),sp=pp.sum(),spp=(pp**2).sum(),syp=(yy*pp).sum(),sse=(res[mk]**2).sum(),sst=(r0[mk]**2).sum(),r2_in=r2in,ic_in=ic_in,n_train=ntr))
                    mk=subsets['grid_all'];dd=dayidx[mk];sse_d=np.bincount(dd,res[mk]**2,ndays);sst_d=np.bincount(dd,r0[mk]**2,ndays);cnt=np.bincount(dd,minlength=ndays)
                    for i in range(ndays):drows.append((h,t,layer,daylab[i],sse_d[i],sst_d[i],int(cnt[i])))
                    if layer in QUINT_LAYERS:
                        pp=yh[mk];yy=y[mk];ed=np.quantile(pp,[.2,.4,.6,.8]);bn=np.searchsorted(ed,pp,side='right')
                        for b_ in range(5):
                            s=bn==b_;qrows.append(dict(horizon=h,target=t,layer=layer,month=tm,q=b_,n=int(s.sum()),sum_pred=pp[s].sum(),sum_actual=yy[s].sum()))
                    if layer in EVENT_LAYERS:
                        evm=subsets['event_all'];crow=(h,t,layer);crows.append((crow,sub_te.event_id.to_numpy()[evm],yh[evm].astype(np.float32),y[evm].astype(np.float32)))
                    if layer in('B1s','FULL1s','FULL1s_Z','FULL_role','B1s_ini','B1s_fol','B1s_own','B1s_oth'):
                        for n_,b_ in zip(nm,beta):mrows.append(dict(horizon=h,target=t,layer=layer,subset='coef',term=n_,coef=b_))
        T['per_horizon'][h]=round(time.perf_counter()-th,1);T[f'gram_s_h{h}']=round(th_gram,1)
    pd.DataFrame(mrows).assign(test_month=tm).to_csv(d/f'{tm}_metrics.csv',index=False)
    pd.DataFrame(drows,columns=['horizon','target','layer','day','sse','sst','n']).to_parquet(d/f'{tm}_daily.parquet',index=False);pd.DataFrame(qrows).to_csv(d/f'{tm}_quint.csv',index=False)
    ev_out=pd.concat([pd.DataFrame({'horizon':c[0][0],'target':c[0][1],'layer':c[0][2],'event_id':c[1],'pred':c[2],'actual':c[3]}) for c in crows],ignore_index=True);ev_out.to_parquet(d/f'{tm}_event_preds.parquet',index=False)
    T['peak_rss_mb']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024;T['total_s']=time.perf_counter()-t0;(OUT/'timing'/f'{tm}.json').write_text(json.dumps(T,indent=1));print('GWF',tm,round(T['total_s']),'s rss',round(T['peak_rss_mb']),'MB',flush=True)
