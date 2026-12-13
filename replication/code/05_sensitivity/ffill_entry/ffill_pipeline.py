"""Forward-filled entries; read-only reuse of frozen D23 primitives.

Existing event/features and six-candidate monthly selection remain unchanged.
All large new artifacts live in the explicitly authorized scratch directory.
"""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
from pathlib import Path
import sys, os, json, time, resource, hashlib
import numpy as np
import pandas as pd

BASE=Path(_fin_config.resolve('repo', ''))
ROOT=Path(_fin_config.resolve('data', 'derived/signal_dataset_v1'))
OUT=ROOT.parent/'ffill_entry_20261208'
RES=BASE/'results/2026-12-08_ffill_entry'
sys.path.insert(0,str(BASE/'code/delay23'))
import common as c
import fit as frozen
MONTHS=[str(m) for m in pd.period_range('2020-01','2026-11',freq='M')]
TESTS=MONTHS[12:]
BUILDS=[('dev',m) for m in MONTHS[:72]]+[('oos',m) for m in MONTHS[60:]]

def origin(sample):
    return ROOT/('wf_v24_delay23' if sample=='dev' else 'wf_v30_oos2026/prepared')

def refpred(m):
    return ROOT/('wf_v24_delay23' if m<'2026' else 'wf_v30_oos2026/A')/'monthly'/f'{m}.parquet'

def dump(name,obj):
    (OUT/'checks'/name).write_text(json.dumps(obj,indent=2,default=lambda v:v.item() if isinstance(v,np.generic) else str(v)))

def sha(p):
    z=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):z.update(b)
    return z.hexdigest()

def build_one(sample,mo):
    t=time.perf_counter();src=origin(sample)/'cache'/f'{mo}.parquet';before=sha(src)
    q=pd.read_parquet(src); pp=ROOT.parent/'stage2_rms_full_v1/features';paths=[pp/f'{mo}.parquet']
    f=pd.read_parquet(paths[0],columns=['clock','spot','perp'])
    nxt=str(pd.Period(mo,'M')+1)
    if nxt<='2026-11' and (sample=='oos' or nxt<'2026'):
        paths.append(pp/f'{nxt}.parquet')
        f=pd.concat([f,pd.read_parquet(paths[-1],columns=['clock','spot','perp'],filters=[('clock','<=',int(f.clock.iloc[-1])+7)])],ignore_index=True)
    clk=f.clock.to_numpy();px=f[['spot','perp']].to_numpy();assert (np.diff(clk)==1).all()
    ix=np.searchsorted(clk,q.start);assert np.array_equal(clk[ix],q.start)
    valid=np.isfinite(px)&(px>0);last=np.maximum.accumulate(np.where(valid,np.arange(len(clk))[:,None],-1),axis=0)
    assert valid[ix].all(),'signal second must have both prices'
    log=np.log(px)*1e4;sg=q.sign.to_numpy();checks=[]
    for L in [1,2]:
        en=ix+L;ex=en+5;se=en.clip(0,len(clk)-1);sx=ex.clip(0,len(clk)-1)
        entidx=last[se];endidx=last[sx];assert (entidx>=ix[:,None]).all()
        assert (entidx<=en[:,None]).all() and (endidx<=ex[:,None]).all()
        ent=px[entidx,np.arange(2)];end=px[endidx,np.arange(2)]
        oldok=(ex<len(clk))&valid[se].all(1)&(endidx>=se[:,None]).all(1)
        for j,leg in enumerate(['cs','cp']):
            direction=sg*(1 if j==0 else -1)
            yy=direction*(log[endidx[:,j],j]-log[entidx[:,j],j])
            gg=direction*((end[:,j]-ent[:,j])/ent[:,j])*1e4
            q[f'f_y_{L}_{leg}']=yy;q[f'f_s_{L}_{leg}']=gg
            q[f'age_L{L}_{leg}']=en-entidx[:,j]
            q[f'signal_price_L{L}_{leg}']=ent[:,j]==px[ix,j]
            # Independent rebuild of exact-entry branch, including original boundary rule.
            oy=direction*(log[endidx[:,j],j]-log[se,j]);oy[~oldok]=np.nan
            og=direction*((end[:,j]-px[se,j])/px[se,j])*1e4;og[~oldok]=np.nan
            for name,v in [('y',oy),('s',og)]:
                ref=q[f'{name}_{L}_5_{leg}'].to_numpy();assert np.array_equal(np.isfinite(v),np.isfinite(ref))
                err=float(np.nanmax(abs(v-ref)));checks.append(dict(sample=sample,month=mo,L=L,leg=leg,check=name,error=err,passed=err<=1e-9))
                assert err<=1e-9
            assert np.isfinite(yy).all() and np.isfinite(gg).all()
        q[f'f_g_L{L}']=q[f'f_s_{L}_cs']+q[f'f_s_{L}_cp']
        q[f'recovered_L{L}']=~np.isfinite(q[f'g_L{L}_h5'])
        for recovered in [False,True]:
            ids=np.flatnonzero(q[f'recovered_L{L}'].to_numpy()==recovered)
            if not len(ids):continue
            a=int(ids[0]);naive=[]
            for j in range(2):
                ep=int(se[a]);xp=int(sx[a])
                while ep>=ix[a] and not valid[ep,j]:ep-=1
                while xp>=0 and not valid[xp,j]:xp-=1
                assert ep>=ix[a] and xp>=0
                naive.append(sg[a]*(1 if j==0 else -1)*(px[xp,j]-px[ep,j])/px[ep,j]*1e4)
            err=abs(sum(naive)-q[f'f_g_L{L}'].iloc[a])
            checks.append(dict(sample=sample,month=mo,L=L,leg='both',check='scalar_ffill_recovered' if recovered else 'scalar_ffill_original',error=float(err),passed=bool(err<=1e-9)))
            assert err<=1e-9
    dest=OUT/'cache'/f'{sample}_{mo}.parquet';q.to_parquet(dest,index=False,compression='zstd')
    assert sha(src)==before
    dump(f'build_{sample}_{mo}.json',dict(checks=checks,source=str(src),sha256=before,price_paths=paths,n=len(q),seconds=time.perf_counter()-t,rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024))
    print('BUILD',sample,mo,len(q),time.perf_counter()-t,flush=True)

def fit_one(k,mode):
    t=time.perf_counter();tm=TESTS[k];sample='dev' if tm<'2026' else 'oos';months=MONTHS[k:k+12]
    paths=[OUT/'cache'/f'{sample}_{m}.parquet' for m in months+[tm]]
    e=pd.concat([pd.read_parquet(p) for p in paths],ignore_index=True)
    e.attrs['raw_month_ends']={m:json.loads((origin(sample)/'checks'/f'build_{m}.json').read_text())['raw_end'] for m in months+[tm]}
    tr0=c.trainmask(e,months);it0=c.trainmask(e,months[:10]);iv0=e.month.isin(months[10:]).to_numpy();te=(e.month==tm).to_numpy()
    assert e.start[tr0].max()+3600<=e.start[te].min() and e.start[it0].max()+3600<=e.start[iv0].min()
    X=e[c.FULL];q=e.loc[te,['event_id','month','day','start','sign','driver','D','log_sigma0']].reset_index(drop=True);q['h']=5
    rows=[];counts=[]
    for L in [1,2]:
        for col in [f'age_L{L}_{leg}' for leg in ['cs','cp']]+[f'signal_price_L{L}_{leg}' for leg in ['cs','cp']]+[f'recovered_L{L}']:
            q[col]=e.loc[te,col].to_numpy()
        for name in ['no_entry','boundary']:q[f'{name}_L{L}']=e.loc[te,f'{name}_L{L}_h5'].to_numpy()
        q[f'g_L{L}']=e.loc[te,f'f_g_L{L}' if mode=='ffill' else f'g_L{L}_h5'].to_numpy()
        names=[f'f_y_{L}_{leg}' if mode=='ffill' else f'y_{L}_5_{leg}' for leg in ['cs','cp']]
        ok=np.isfinite(e[names]).all(1).to_numpy();tr=tr0&ok;it=it0&ok;iv=iv0&ok
        p=c.Prep().fit(X,tr);ip=c.Prep().fit(X,it)
        A=p.transform(X,tr);B=p.transform(X,te);C=ip.transform(X,it);V=ip.transform(X,iv)
        ai=[j for j in range(1,A.shape[1]) if A[:,j].std()>1e-12];ci=[j for j in range(1,C.shape[1]) if C[:,j].std()>1e-12]
        counts.append(dict(month=tm,mode=mode,L=L,n_train_base=int(tr0.sum()),n_train=int(tr.sum()),n_test=int(te.sum()),n_test_valid=int((te&ok).sum()),purge_s=int(e.start[te].min()-e.start[tr].max()),inner_purge_s=int(e.start[iv].min()-e.start[it].max())))
        for leg,col in zip(['cs','cp'],names):
            yr=e[col].to_numpy();y=c.clipy(yr[tr]);v=c.clipy(yr[it]);mu=y.mean();sd=y.std() or 1.;cm=v.mean();cs=v.std() or 1.
            q[f'y_L{L}_{leg}']=yr[te]
            q[f'p_{L}_{leg}_O23']=c.ols(A[:,[0]+ai],y,B[:,[0]+ai])[0]
            trials=[]
            for conf in frozen.EXP:
                rec=frozen.tune(C[:,ci],(v-cm)/cs,V[:,ci],(yr[iv]-cm)/cs,conf);trials.append(rec);rows.append(dict(month=tm,mode=mode,L=L,leg=leg,**rec))
            r=min(trials,key=lambda z:z['loss'])
            model=frozen.HistGradientBoostingRegressor(**frozen.params((r['lr'],r['leaves'],r['depth'])),max_iter=r['best_iter'])
            model.fit(A[:,ai],(y-mu)/sd);q[f'p_{L}_{leg}_T23']=model.predict(B[:,ai])*sd+mu
            print('FIT',tm,mode,L,leg,round(time.perf_counter()-t,2),flush=True)
        for model in ['O23','T23']:q[f'x_{model}_L{L}']=q[f'p_{L}_cs_{model}']+q[f'p_{L}_cp_{model}']
    q.to_parquet(OUT/'monthly'/f'{mode}_{tm}.parquet',index=False,compression='zstd')
    pd.DataFrame(rows).to_csv(OUT/'checks'/f'trials_{mode}_{tm}.csv',index=False)
    dump(f'fit_{mode}_{tm}.json',dict(counts=counts,seconds=time.perf_counter()-t,rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,inputs=paths))

def verify_pilot(k):
    tm=TESTS[k];d=pd.read_parquet(OUT/'monthly'/f'exact_{tm}.parquet');ref=pd.read_parquet(refpred(tm),filters=[('h','==',5)])
    assert d.event_id.tolist()==ref.event_id.tolist();rows=[]
    for L in [1,2]:
        for col in [f'g_L{L}']+[f'p_{L}_{leg}_{m}' for m in ['O23','T23'] for leg in ['cs','cp']]:
            a=d[col].to_numpy();b=ref[col].to_numpy();m=np.isfinite(a)&np.isfinite(b)
            err=float(abs(a[m]-b[m]).max());same=np.array_equal(np.isfinite(a),np.isfinite(b))
            rows.append(dict(month=tm,column=col,error=err,validity_equal=same,passed=same and err<=1e-9))
    pd.DataFrame(rows).to_csv(RES/'tables'/f'pilot_{tm}.csv',index=False)
    assert all(r['passed'] for r in rows),rows

if __name__=='__main__':
    cmd=sys.argv[1];k=int(sys.argv[2]) if len(sys.argv)>2 else int(os.environ['SLURM_ARRAY_TASK_ID'])
    if cmd=='build':
        for sample,mo in BUILDS[k*4:(k+1)*4]:build_one(sample,mo)
    elif cmd=='fit':
        for mode in ['ffill','exact']:
            if not (OUT/'checks'/f'fit_{mode}_{TESTS[k]}.json').exists():fit_one(k,mode)
    elif cmd=='pilot':
        fit_one(k,'exact');fit_one(k,'ffill');verify_pilot(k)
