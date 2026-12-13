# Resolve all research paths through the public package configuration.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / 'config.py').is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
_fin_sys.path.insert(0, str(_fin_package.parent))
from replication.code.driver_v8.atomic import atomic_csv, atomic_parquet
_fin_sys.path.insert(0, str(_fin_package.parent))
"""Version A/B descriptive daily-SSE aggregation, Slurm only."""
import os,sys,json,time,resource
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
sys.path.insert(0, _fin_config.resolve('legacy', 'scripts'))
from signal_io import ROOT,DEV_MONTHS,load_dev
BASE=Path(_fin_config.resolve('repo', ''))
OUT=BASE/'results/2026-12-02_driver_asymmetry'
PART=OUT/'parts';PART.mkdir(parents=True, exist_ok=True)
MONTHS=DEV_MONTHS[12:]
H=[1,5,10,30,60]
DRIVERS=['perp_dominant','spot_dominant','balanced']
Q_LABELS=['q=0','(0,0.2]','(0.2,0.4]','(0.4,0.6]','(0.6,0.8]','(0.8,1)','q=1']
def qbins(q):
    assert q.between(0,1).all()
    return np.select([q.eq(0),q.le(.2),q.le(.4),q.le(.6),q.le(.8),q.lt(1),q.eq(1)],Q_LABELS,default='invalid')
TARGETS=[f'Y_c{x}_{s}' for s in ['norm','bps'] for x in 'sp']
LAYERS=['L0','B1s_own','B1s']
def prepare():
    e=load_dev(['event_id','month','day','driver','q','D','sigma0'],MONTHS)
    assert e.event_id.is_unique and e[['driver','q']].notna().all().all()
    cuts=e.q.quantile([0,.2,.4,.6,.8,1]).to_numpy()
    atomic_csv(pd.DataFrame({'quantile':[0,.2,.4,.6,.8,1],'q':cuts}), OUT/'tables/q_cutpoints.csv',index=False)
    q=qbins(e.q)
    atomic_csv(pd.DataFrame([dict(q_bin=label,n=int((q==label).sum()),share=float((q==label).mean()),sample_flag='small sample' if (q==label).sum()<5000 else '') for label in Q_LABELS]), OUT/'tables/q_fixed_intervals.csv',index=False)
    e['year']=e.month.str[:4]
    atomic_csv(counts(e,'events',0), PART/'event_counts.csv',index=False)
    (OUT/'qc/event_universe.json').write_text(json.dumps({'n':len(e),'months':MONTHS,'q_cutpoints':cuts.tolist()},indent=2))
def counts(e,v,h):
    rows=[]
    for year,p in e.groupby('year'):
        for driver,z in p.groupby('driver'):
            rows.append(dict(variant=v,horizon=h,driver=driver,year=year,n=len(z),share=len(z)/len(p),D_median=z.D.median(),sigma0_median=z.sigma0.median()))
    return pd.DataFrame(rows)
def read(v,h,m,version,driver=''):
    directory=f'wf_v4_{v}' if version=='A' else f'wf_v8_{"perp" if driver=="perp_dominant" else "spot"}_dom'
    path=ROOT/directory/'tasks'/f'{m}_h{h}_main_preds.parquet'
    if not path.exists():
        assert version=='B' and path.with_name(f'{m}_h{h}_skipped.json').exists(),str(path)
        return None
    names=pq.read_schema(path).names
    mapping={l:(l if f'Y_cs_norm_{l}' in names else {'B1s_own':'B_own','B1s':'B'}.get(l,l)) for l in LAYERS}
    p=pd.read_parquet(path,columns=['event_id','day']+[f'{t}_{l}' for t in TARGETS for l in ['actual']+list(mapping.values())])
    p=p.rename(columns={f'{t}_{s}':f'{t}_{l}' for t in TARGETS for l,s in mapping.items() if s!=l})
    e=load_dev(['event_id','driver','q','D','sigma0'],[m])
    assert p.event_id.is_unique and e.event_id.is_unique
    p=p.merge(e,on='event_id',how='left',validate='one_to_one')
    assert p[['driver','q']].notna().all().all()
    assert all(np.isfinite(p[f'{t}_{l}']).all() for t in TARGETS for l in ['actual']+LAYERS)
    p['month']=m;p['year']=m[:4]
    return p
def verdict(lo,hi):
    return 'perpetual-to-spot larger' if lo>0 else 'spot-to-perpetual larger' if hi<0 else 'indistinguishable'
def evaluate(p,h,v,version,kind,subset):
    day,di=np.unique(p.day.to_numpy(),return_inverse=True);nd=len(day)
    assert nd>=7,(v,h,kind,subset,nd)
    daily={}
    for t in TARGETS:
        y=p[f'{t}_actual'].to_numpy()
        daily[t]={l:np.bincount(di,(y-p[f'{t}_{l}'].to_numpy())**2,minlength=nd) for l in LAYERS}
    rng=np.random.default_rng(20261202+10*h);B=9999;L=7
    starts=rng.integers(0,nd-L+1,(B,int(np.ceil(nd/L))))
    rows=[]
    for scale in ['norm','bps']:
        s=daily[f'Y_cs_{scale}'];p_=daily[f'Y_cp_{scale}']
        ds=s['L0'];dp=p_['L0'];gs=s['B1s_own']-s['B1s'];gp=p_['B1s_own']-p_['B1s']
        a=100*gs.sum()/ds.sum();b=100*gp.sum()/dp.sum()
        bs=np.empty(B);bp=np.empty(B)
        for k in range(0,B,128):
            ix=(starts[k:k+128,:,None]+np.arange(L)).reshape(-1,starts.shape[1]*L)[:,:nd]
            bs[k:k+128]=100*gs[ix].sum(1)/ds[ix].sum(1);bp[k:k+128]=100*gp[ix].sum(1)/dp[ix].sum(1)
        row=dict(version=version,variant=v,horizon=h,target_scale=scale,kind=kind,subset=subset,n=len(p),n_days=nd,inc_spot=a,inc_perp=b,diff=a-b,ratio=a/b,bootstrap_seed=20261202+10*h,mapped_from='B1s_own->B1s')
        for name,vals in [('inc_spot',bs),('inc_perp',bp),('diff',bs-bp)]:row[name+'_ci_lo'],row[name+'_ci_hi']=np.quantile(vals,[.025,.975])
        row['verdict']=verdict(row['diff_ci_lo'],row['diff_ci_hi']);rows.append(row)
    return rows,{t:{l:float(x.sum()) for l,x in d.items()} for t,d in daily.items()}
def part(version,v,h,pilot=False):
    started=time.perf_counter();rows=[];cnt=[];qc={};months=MONTHS[:1] if pilot else MONTHS
    cuts=pd.read_csv(OUT/'tables/q_cutpoints.csv').q.to_numpy()
    for driver in ([''] if version=='A' else DRIVERS[:2]):
        frames=[read(v,h,m,version,driver) for m in months];frames=[p for p in frames if p is not None]
        p=pd.concat(frames,ignore_index=True);assert p.event_id.is_unique
        cnt.append(counts(p, v if version=='A' else 'B_'+driver,h))
        if version=='A':
            groups=[('all','all',np.ones(len(p),bool))]+[('driver',d,p.driver.eq(d)) for d in DRIVERS]
            if not pilot:
                periods=np.where(p.day<'2022-07-08','P1',np.where(p.day<'2023-03-22','P2','P3'))
                groups += [('period',d+'|'+period,p.driver.eq(d)&(periods==period)) for d in DRIVERS[:2] for period in ['P1','P2','P3']]
                qbin=qbins(p.q)
                groups += [('q_bin',label,qbin==label) for label in Q_LABELS]
        else:groups=[('driver',driver,np.ones(len(p),bool))]
        sums={}
        for kind,sub,sel in groups:
            out,ss=evaluate(p.loc[sel],h,v,version,kind,sub)
            for row in out:row['share']=int(np.sum(sel))/len(p);row['sample_flag']='small sample' if int(np.sum(sel))<5000 else ''
            rows.extend(out);sums[sub]=ss
        if version=='A':
            errors=[abs(sums['all'][t][l]-sum(sums[d][t][l] for d in DRIVERS)) for t in TARGETS for l in LAYERS]
            qc['sse_partition_max_abs']=max(errors);assert max(errors)<1e-6
            ref=pd.read_csv(BASE/'results/2026-12-01_missing_data_rule/tables/asymmetry_absolute.csv')
            if not pilot:
                errs=[]
                for row in rows[:2]:
                    r=ref[(ref['sample']=='all')&(ref.variant==v)&(ref.horizon==h)&(ref.target_scale==row['target_scale'])].iloc[0]
                    errs.extend([abs(row[a]-r[b]) for a,b in [('inc_spot','inc_spot_target'),('inc_perp','inc_perp_target'),('diff','diff_abs')]])
                qc['reference_max_abs']=max(errs);assert max(errs)<1e-6
    tag=f'{version}_{v}_h{h}'+('_pilot' if pilot else '')
    atomic_csv(pd.DataFrame(rows), PART/f'{tag}.csv',index=False);atomic_csv(pd.concat(cnt), PART/f'{tag}_counts.csv',index=False)
    qc.update(wall_s=time.perf_counter()-started,peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,n_rows=len(rows))
    (OUT/'qc'/f'{tag}.json').write_text(json.dumps(qc,indent=2));print(tag,qc,flush=True)
def merge():
    a=pd.concat([pd.read_csv(PART/f'A_{v}_h{h}.csv') for v in ['K5','K1'] for h in H],ignore_index=True)
    a['mapped_from']='B1s_own->B1s'
    b=pd.concat([pd.read_csv(PART/f'B_K5_h{h}.csv') for h in H],ignore_index=True)
    for key,z in a.groupby(['variant','horizon','target_scale']):
        assert z[z.kind=='q_bin'].n.sum()==z[z.kind=='all'].n.iloc[0],key
        assert z[z.kind=='period'].n.sum()==z[(z.kind=='driver')&z.subset.isin(DRIVERS[:2])].n.sum(),key
    for kind,name in [('driver','asymmetry_by_driver'),('period','asymmetry_by_driver_period'),('q_bin','asymmetry_by_q_bin')]:
        z=a[a.kind==kind].copy()
        if kind=='period':z[['driver','period']]=z.subset.str.split('|',regex=False,expand=True)
        if kind=='driver':z['driver']=z.subset
        if kind=='q_bin':z['q_bin']=z.subset
        atomic_csv(z, OUT/f'tables/{name}.csv',index=False)
    atomic_csv(a[a.kind=='all'], OUT/'tables/asymmetry_all.csv',index=False);atomic_csv(b, OUT/'tables/asymmetry_refit_by_driver.csv',index=False)
    counts=pd.concat([pd.read_csv(PART/'event_counts.csv')]+[pd.read_csv(PART/f'{ver}_{v}_h{h}_counts.csv') for ver,v in [('A','K5'),('A','K1'),('B','K5')] for h in H])
    atomic_csv(counts, OUT/'tables/subset_counts.csv',index=False)
    checks=[]
    for _,r in pd.concat([a[a.kind=='driver'],b]).iterrows():
        name=r.variant if r.version=='A' else 'B_'+r.subset
        n=int(counts[(counts.variant==name)&(counts.horizon==r.horizon)&(counts.driver==r.subset)].n.sum())
        checks.append(dict(version=r.version,variant=r.variant,horizon=r.horizon,driver=r.subset,target_scale=r.target_scale,n_table=int(r.n),n_counts=n,passed=int(r.n)==n))
    atomic_csv(pd.DataFrame(checks), OUT/'qc/subset_count_checks.csv',index=False);assert all(r['passed'] for r in checks)
    verdicts=[]
    for h in [1,5]:
        for scale in ['norm','bps']:
            row=dict(horizon=h,target_scale=scale)
            for version,df in [('A',a[(a.variant=='K5')&(a.kind=='driver')]),('B',b),('A_K1',a[(a.variant=='K1')&(a.kind=='driver')])]:
                z=df[(df.horizon==h)&(df.target_scale==scale)].set_index('subset').verdict
                u,w=z['perp_dominant'],z['spot_dominant']
                row[version]='Predictive power follows the leader (frequency explanation)' if (u,w)==('perpetual-to-spot larger','spot-to-perpetual larger') else 'perpetual consistently more informative' if (u,w)==('perpetual-to-spot larger','perpetual-to-spot larger') else 'partially follows the leader; insufficient evidence' if (u,w)==('perpetual-to-spot larger','indistinguishable') else 'mixed and unclassified'
            row['agreement']=row['A']==row['B'];verdicts.append(row)
    atomic_csv(pd.DataFrame(verdicts), OUT/'tables/verdict.csv',index=False)
if __name__=='__main__':
    assert os.environ.get('SLURM_JOB_ID'),'Slurm required'
    mode=sys.argv[1]
    if mode=='prepare':prepare()
    elif mode=='merge':merge()
    else:
        if len(sys.argv)>2:version,v,h=sys.argv[2],sys.argv[3],int(sys.argv[4])
        else:
            i=int(os.environ['SLURM_ARRAY_TASK_ID']);version='A';v=['K5','K1'][i//5];h=H[i%5]
        part(version,v,h,mode=='pilot')
