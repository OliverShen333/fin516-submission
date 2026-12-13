"""Parallel summary, exact legacy reconciliation, and recovered-event diagnostics."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
from ffill_pipeline import *
from scipy.stats import rankdata
import math

THETA=['all','0','0.25','0.5','1','2','3','5']
COST={'retail_outside':28.,'retail_zero':8.,'VIP9_outside':11.4,'VIP9_zero':3.4}
SEED=20261553
EDGE=[int(pd.Timestamp(s,tz='UTC').timestamp()) for s in ['2022-07-08 14:00','2023-03-22']]

def weights(nd,seed):
    b=min(7,nd);nb=math.ceil(nd/b);w=np.zeros((9999,nd))
    rng=np.random.default_rng(seed)
    for a in range(0,9999,128):
        z=min(128,9999-a);starts=rng.integers(0,nd-b+1,size=(z,nb))
        ix=(starts[:,:,None]+np.arange(b)).reshape(z,-1)[:,:nd]
        np.add.at(w,(np.arange(a,a+z)[:,None],ix),1)
    return w

def load_all(sample,mode):
    months=TESTS[:60] if sample=='2021-2025' else TESTS[60:]
    if mode=='reference':
        df=pd.concat([pd.read_parquet(refpred(m),filters=[('h','==',5)]) for m in months],ignore_index=True)
        # Log targets are in immutable source caches rather than monthly predictions.
        for L in [1,2]:
            for leg in ['cs','cp']:
                df[f'y_L{L}_{leg}']=np.concatenate([pd.read_parquet(origin('dev' if m<'2026' else 'oos')/'cache'/f'{m}.parquet',columns=[f'y_{L}_5_{leg}']).iloc[:,0].to_numpy() for m in months])
        return df
    return pd.concat([pd.read_parquet(OUT/'monthly'/f'{mode}_{m}.parquet') for m in months],ignore_index=True)

def grid(d,model,L,seed):
    days,di=np.unique(d.day.astype(str),return_inverse=True);w=weights(len(days),seed)
    x=d[f'x_{model}_L{L}'].to_numpy();g=d[f'g_L{L}'].to_numpy();zero=(d.start.to_numpy()+L>=EDGE[0])&(d.start.to_numpy()+L<EDGE[1])
    rows=[]
    for scope,sm in [('all',np.ones(len(d),bool)),('applicable_outside',~zero),('applicable_zero',zero)]:
        if not sm.any():continue
        # Legacy applicable-window intervals resample observed days of that window.
        dd=d.loc[sm];_,ii=np.unique(dd.day.astype(str),return_inverse=True);ww=w if scope=='all' else weights(ii.max()+1,seed)
        gx=g[sm];xx=x[sm];zz=zero[sm];nd=ww.shape[1]
        scenarios={'gross':np.zeros(len(dd))}
        if scope=='all':
            scenarios.update({s:np.full(len(dd),v) for s,v in COST.items()})
            scenarios.update(retail_dated=np.where(zz,8.,28.),VIP9_dated=np.where(zz,3.4,11.4))
        else:scenarios.update({s:np.full(len(dd),v) for s,v in COST.items() if s.endswith('_zero' if scope=='applicable_zero' else '_outside')})
        arrays=[];meta=[]
        for theta in THETA:
            sel=(xx>=(-np.inf if theta=='all' else float(theta)))&np.isfinite(gx)
            for scenario,cost in scenarios.items():
                v=gx[sel]-cost[sel];n=len(v)
                arrays.extend([np.bincount(ii[sel],minlength=nd),np.bincount(ii[sel],weights=v,minlength=nd)])
                meta.append(dict(scope=scope,model=model,L=L,h=5,theta=theta,scenario=scenario,n=n,n_selected=int((xx>=(-np.inf if theta=='all' else float(theta))).sum()),mean=float(v.mean()) if n else np.nan,gross_mean=float(gx[sel].mean()) if n else np.nan,cost_mean=float(cost[sel].mean()) if n else np.nan,n_days=nd,block_days=7,reps=9999,seed=seed))
        sim=ww@np.column_stack(arrays)
        for j,row in enumerate(meta):
            with np.errstate(invalid='ignore',divide='ignore'):b=sim[:,2*j+1]/sim[:,2*j]
            finite=np.isfinite(b);row['lo'],row['hi']=np.quantile(b[finite],[.025,.975]) if finite.any() else (np.nan,np.nan)
            row['valid_reps']=int(finite.sum());rows.append(row)
    return pd.DataFrame(rows)

def ics(d,ref,model,L):
    rows=[];common=(ref.driver!='balanced').to_numpy()
    for ell in [0,1,2]:common &= np.isfinite(ref[f'g_L{ell}'])
    for subset,mask in [('all_events',np.ones(len(d),bool)),('nonbalanced',(d.driver!='balanced').to_numpy()),('original_common',common)]:
        for target in ['simple_sum','log_sum','spot_log','perp_log']:
            x=d[f'x_{model}_L{L}'].to_numpy() if target.endswith('sum') else d[f'p_{L}_{"cs" if target=="spot_log" else "cp"}_{model}'].to_numpy()
            y=d[f'g_L{L}'].to_numpy() if target=='simple_sum' else sum(d[f'y_L{L}_{leg}'].to_numpy() for leg in ['cs','cp']) if target=='log_sum' else d[f'y_L{L}_{"cs" if target=="spot_log" else "cp"}'].to_numpy()
            m=mask&np.isfinite(x)&np.isfinite(y);xx=x[m];yy=y[m];dd=d.loc[m];n=len(xx)
            if n<2:continue
            days,di=np.unique(dd.day.astype(str),return_inverse=True)
            a=np.column_stack([np.bincount(di,weights=z,minlength=len(days)) for z in [np.ones(n),xx,yy,xx*xx,yy*yy,xx*yy]])
            def corr(s):
                nn,sx,sy,sxx,syy,sxy=np.moveaxis(s,-1,0)
                with np.errstate(invalid='ignore',divide='ignore'):return (sxy-sx*sy/nn)/np.sqrt((sxx-sx*sx/nn)*(syy-sy*sy/nn))
            draws=corr(weights(len(days),SEED)@a);lo,hi=np.nanquantile(draws,[.025,.975])
            monthly=[np.corrcoef(xx[z],yy[z])[0,1] for z in [(dd.month.to_numpy()==m) for m in sorted(dd.month.unique())] if z.sum()>1]
            rows.append(dict(model=model,L=L,h=5,subset=subset,target=target,n=n,ic=float(corr(a.sum(0))),lo=lo,hi=hi,rank_ic=float(np.corrcoef(rankdata(xx),rankdata(yy))[0,1]),monthly_ic_mean=float(np.nanmean(monthly)),seed=SEED,reps=9999,block_days=7))
    return pd.DataFrame(rows)

def evaluate(k):
    sample=['2021-2025','2026'][k//4];model=['O23','T23'][(k//2)%2];L=k%2+1;tag=f'{sample}_{model}_L{L}'
    ref=load_all(sample,'reference');rows=[];ic=[]
    for mode in ['exact','ffill','reference']:
        d=ref if mode=='reference' else load_all(sample,mode)
        assert d.event_id.tolist()==ref.event_id.tolist()
        gg=grid(d,model,L,20262405 if mode=='reference' else SEED);gg['mode']=mode;gg['sample']=sample;rows.append(gg)
        ii=ics(d,ref,model,L);ii['mode']=mode;ii['sample']=sample;ic.append(ii)
        if mode=='exact':
            # Keep original-seed intervals separately for numeric legacy parity.
            check=grid(d,model,L,20262405);check['sample']=sample;check.to_csv(OUT/'parts'/f'old_seed_{tag}.csv',index=False)
        print('EVALUATE',tag,mode,flush=True)
    pd.concat(rows,ignore_index=True).to_csv(OUT/'parts'/f'grid_{tag}.csv',index=False)
    pd.concat(ic,ignore_index=True).to_csv(OUT/'parts'/f'ic_{tag}.csv',index=False)

def diagnostics():
    pred=[];build=[];count=[];ages=[];features=[];icchecks=[]
    for sample in ['2021-2025','2026']:
        d=load_all(sample,'ffill');ref=load_all(sample,'reference');exact=load_all(sample,'exact')
        published=pd.read_csv(BASE/('results/2026-12-05_delay23_monthly/tables/pooled_ic_calibration.csv' if sample=='2021-2025' else 'results/2026-12-06_oos2026_run/tables/delay_metrics_2026-01_2026-11.csv'))
        for model in ['O23','T23']:
            for target in ['simple_sum','log_sum']:
                groups=[('ALL',np.ones(len(ref),bool))] if sample=='2021-2025' else [(m,(ref.month==m).to_numpy()) for m in sorted(ref.month.unique())]
                for month,mask in groups:
                    x=exact[f'x_{model}_L1'].to_numpy();y=exact.g_L1.to_numpy() if target=='simple_sum' else exact.y_L1_cs.to_numpy()+exact.y_L1_cp.to_numpy()
                    valid=mask&np.isfinite(x)&np.isfinite(y);value=float(np.corrcoef(x[valid],y[valid])[0,1])
                    p=published[(published.h==5)&(published.model==model)&(published.target==(target.replace('_sum','') if sample=='2021-2025' else target))]
                    if sample=='2026':p=p[p.month==month]
                    assert len(p)==1
                    old=float(p.iloc[0].ic);err=abs(value-old);n=int(valid.sum());oldn=int(p.iloc[0].n)
                    icchecks.append(dict(sample=sample,month=month,model=model,L=1,h=5,target=target,ic=value,ic_published=old,error=err,n=n,n_published=oldn,passed=err<=1e-9 and n==oldn))
        for mo in sorted(d.month.unique()):
            mask=d.month==mo;a=exact.loc[mask];b=ref.loc[mask]
            for L in [1,2]:
                for col in [f'g_L{L}']+[f'p_{L}_{leg}_{m}' for m in ['O23','T23'] for leg in ['cs','cp']]+[f'x_{m}_L{L}' for m in ['O23','T23']]:
                    x=a[col].to_numpy();y=b[col].to_numpy();valid=np.isfinite(x)&np.isfinite(y)
                    err=float(abs(x[valid]-y[valid]).max()) if valid.any() else 0.
                    same=np.array_equal(np.isfinite(x),np.isfinite(y));pred.append(dict(sample=sample,month=mo,column=col,error=err,validity_equal=same,passed=same and err<=1e-9))
        for L in [1,2]:
            recovered=d[f'recovered_L{L}'].to_numpy(bool);n=len(d)
            bothsame=d[f'signal_price_L{L}_cs']&d[f'signal_price_L{L}_cp']
            count.append(dict(sample=sample,L=L,n_signals=n,n_original=int(np.isfinite(ref[f'g_L{L}']).sum()),n_ffill=int(np.isfinite(d[f'g_L{L}']).sum()),n_recovered=int(recovered.sum()),recovered_share=float(recovered.mean()),no_entry=int(d[f'no_entry_L{L}'].sum()),boundary=int(d[f'boundary_L{L}'].sum()),recovered_both_entry_prices_equal_signal_share=float(bothsame[recovered].mean())))
            for population,mask in [('all',np.ones(n,bool)),('recovered',recovered),('original',~recovered)]:
                z=d.loc[mask]
                for leg in ['cs','cp']:
                    for age,group in z.groupby(f'age_L{L}_{leg}'):
                        ages.append(dict(sample=sample,L=L,population=population,leg=leg,age_s=age,n=len(group),share=len(group)/len(z),entry_equals_signal_share=float(group[f'signal_price_L{L}_{leg}'].mean())))
                pair=z.groupby([f'age_L{L}_cs',f'age_L{L}_cp'])
                for (a,b),group in pair:
                    ages.append(dict(sample=sample,L=L,population=population,leg='both',age_s=max(a,b),age_spot_s=a,age_perp_s=b,n=len(group),share=len(group)/len(z),entry_equals_signal_share=float((group[f'signal_price_L{L}_cs']&group[f'signal_price_L{L}_cp']).mean())))
                periods=np.array(['2026']*len(z),dtype=object)
                if sample=='2021-2025':
                    ts=pd.to_datetime(z.start,unit='s',utc=True)
                    periods=np.select([ts<pd.Timestamp('2022-07-08',tz='UTC'),ts<pd.Timestamp('2023-03-22',tz='UTC'),ts<pd.Timestamp('2024-01-01',tz='UTC'),ts<pd.Timestamp('2025-01-01',tz='UTC')],['P0','P1','P2a','P2b'],default='P2c')
                groups=[('pooled','ALL',z)]+[('period',p,z.loc[periods==p]) for p in sorted(set(periods))]+[('month',m,z[z.month==m]) for m in sorted(z.month.unique())]
                for scope,period,zz in groups:
                    row=dict(sample=sample,L=L,population=population,scope=scope,period=period,n=len(zz),share_of_population=len(zz)/len(z) if len(z) else np.nan)
                    for label,v in [('D',zz.D.to_numpy()),('sigma',np.exp(zz.log_sigma0.to_numpy()))]:
                        row.update({f'{label}_{key}':float(val) for key,val in zip(['mean','q10','q50','q90'],[v.mean(),*np.quantile(v,[.1,.5,.9])])})
                    features.append(row)
    for p in sorted((OUT/'checks').glob('build_*.json')):build.extend(json.loads(p.read_text())['checks'])
    for name,rows in [('prediction_reconciliation',pred),('target_reconciliation',build),('event_counts',count),('fill_age_distribution',ages),('recovered_features',features),('published_ic_reconciliation',icchecks)]:pd.DataFrame(rows).to_csv(RES/'tables'/f'{name}.csv',index=False)
    ff=pd.DataFrame(features);keys=['sample','L','scope','period']
    recovery=ff[ff.population=='all'][keys+['n']].rename(columns={'n':'n_signals'}).merge(ff[ff.population=='recovered'][keys+['n','D_q50','sigma_q50']],on=keys,how='left').rename(columns={'n':'n_recovered','D_q50':'D_recovered_q50','sigma_q50':'sigma_recovered_q50'})
    recovery['n_recovered']=recovery.n_recovered.fillna(0).astype(int);recovery['recovered_share']=recovery.n_recovered/recovery.n_signals
    recovery.to_csv(RES/'tables/recovery_by_period.csv',index=False)
    train=[]
    for p in sorted((OUT/'checks').glob('fit_*.json')):train.extend(json.loads(p.read_text())['counts'])
    train=pd.DataFrame(train);newtrain=train[train['mode']=='ffill']
    assert len(newtrain)==142 and (newtrain.n_train==newtrain.n_train_base).all() and (newtrain.n_test==newtrain.n_test_valid).all()
    assert all(r['n_signals']==r['n_ffill'] for r in count)
    train.to_csv(RES/'tables/training_counts.csv',index=False)

if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='diagnostics':diagnostics()
    else:
        k=int(sys.argv[1]) if len(sys.argv)>1 else int(os.environ['SLURM_ARRAY_TASK_ID'])
        diagnostics() if k==8 else evaluate(k)
