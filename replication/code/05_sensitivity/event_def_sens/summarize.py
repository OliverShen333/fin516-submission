"""Daily sufficient-statistic bootstrap, pooled Pearson IC and paired IC gaps."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import sys,os,json
import pandas as pd
import numpy as np
from event_def_pipeline import BASE,ROOT,OUT,RES,MONTHS,VARIANTS,variant_root
SEED=20261553;REPS=9999
PERIODS={'dev':('2021-01-01','2026-01-01'),'2026':('2026-01-01','2026-12-01'),'P1':('2021-01-01','2022-07-08'),'P2':('2022-07-08','2023-03-22'),'P3':('2023-03-22','2026-01-01'),'P3a':('2023-03-22','2024-01-01'),'P3b':('2024-01-01','2025-01-01'),'P3c':('2025-01-01','2026-01-01')}
for boundary in ['2022-07-08','2023-03-22']:
    t=pd.Timestamp(boundary)
    PERIODS[boundary+'_before30']=((t-pd.Timedelta(days=30)).strftime('%Y-%m-%d'),boundary)
    PERIODS[boundary+'_after30']=(boundary,(t+pd.Timedelta(days=30)).strftime('%Y-%m-%d'))

def daily(d,a):
    days,ix=np.unique(d.day.astype(str),return_inverse=True)
    return np.column_stack([np.bincount(ix,weights=x,minlength=len(days)) for x in a])

def bootstrap(a,fun):
    n=len(a);b=min(7,n);nb=(n+b-1)//b;rem=n-(nb-1)*b
    pref=np.vstack([np.zeros((1,a.shape[1])),np.cumsum(a,axis=0)]);full=pref[b:]-pref[:-b];tail=pref[rem:]-pref[:-rem];rng=np.random.default_rng(SEED);out=[]
    for k in range(0,REPS,128):
        starts=rng.integers(0,n-b+1,(min(128,REPS-k),nb));s=full[starts[:,:-1]].sum(1)+tail[starts[:,-1]];out.append(fun(s))
    samples=np.concatenate(out);return np.nanquantile(samples,[.025,.975],axis=0)

def moments(y,x):return [np.ones(len(y)),y,x,y*y,x*x,y*x]
def corr(s):
    n,y,x,yy,xx,yx=np.moveaxis(s,-1,0)
    return (yx-y*x/n)/np.sqrt((yy-y*y/n)*(xx-x*x/n))

def main(variant):
    dest=variant_root(variant)
    d=pd.concat([pd.read_parquet(dest/'events'/f'{m}.parquet') for m in MONTHS if m>='2021'],ignore_index=True);rows=[]
    def add(period,stat,value,n,lo=np.nan,hi=np.nan,boot=False):rows.append({'variant':variant,'sample/period':period,'statistic':stat,'value':value,'lo':lo,'hi':hi,'n':n,'seed':SEED if boot else '', 'reps':REPS if boot else ''})
    for p,(lo,hi) in PERIODS.items():
        raw=d[d.day.ge(lo)&d.day.lt(hi)];history=raw[raw.hist_ok_h1]
        cutoff=pd.Timestamp('2026-11-30 23:59:59' if p=='2026' else '2025-12-31 23:59:59',tz='UTC').timestamp()
        e=history[history.start+5<=cutoff];q=history[history.driver.ne('balanced')]
        add(p,'raw_events',len(raw),len(raw));add(p,'history_qualified_events',len(history),len(history));add(p,'qualified_events',len(e),len(e));add(p,'dominant_events',len(q),len(q));add(p,'D_median',e.D.median(),len(e))
        a=daily(e,[np.ones(len(e)),e.driver.eq('perp_dominant').to_numpy(float)]);fun=lambda s:s[...,1]/s[...,0];ci=bootstrap(a,fun);add(p,'perp_share',fun(a.sum(0)),len(e),*ci,boot=True)
        if p in ['P3','P3a','P3b','P3c','2026']:
            cs=q.sign*q.ys_h5;cp=-q.sign*q.yp_h5;s=q.driver.eq('spot_dominant');L=np.where(s,cs,cp);F=np.where(s,cp,cs)
            a=daily(q,[q.D.to_numpy(),F,L]);fun=lambda z:np.stack([z[...,1]/z[...,0],z[...,2]/z[...,0],(z[...,1]-z[...,2])/z[...,0]],axis=-1);ci=bootstrap(a,fun);v=fun(a.sum(0))
            for j,stat in enumerate(['F_over_D','L_over_D','F_minus_L_over_D']):add(p,stat,v[j],len(q),ci[0,j],ci[1,j],True)
    parity=[]
    legref=pd.read_csv(BASE/'results/2026-12-08_leg_data/tables/table2_legs_wide.csv',float_precision='round_trip',dtype={'sample':str})
    for p in ['dev','2026']:
        months=[m for m in MONTHS[12:] if (m<'2026')==(p=='dev')]
        e=pd.concat([pd.read_parquet(dest/'predictions'/f'{m}.parquet') for m in months],ignore_index=True);e=e[e.driver.ne('balanced')]
        for leg in ['spot','perp']:
            target='Y_'+('cs' if leg=='spot' else 'cp')+'_bps';y=e[target+'_actual'].to_numpy();t=e[target+'__frozen__T23'].to_numpy();o=e[target+'__frozen__O23'].to_numpy()
            a=daily(e,moments(y,t)+moments(y,o));fun=lambda s:np.stack([corr(s[...,:6]),corr(s[...,6:]),corr(s[...,:6])-corr(s[...,6:])],axis=-1);v=fun(a.sum(0));ci=bootstrap(a,fun)
            for j,model in enumerate(['T23','O23','T23_minus_O23']):
                add(p,f'{leg}_{model}_ic',v[j],len(e),ci[0,j],ci[1,j],True)
                if variant=='base' and model!='T23_minus_O23':
                    id=f'{model}/{p}/{leg}';sample='2021-2025' if p=='dev' else '2026';ref=float(legref[legref.model.eq(model)&legref.scale.eq('bps')&legref['sample'].eq(sample)].iloc[0][leg+'_leg_ic']);parity.append(dict(id=id,computed=v[j],reference=ref,delta=v[j]-ref,passed=abs(v[j]-ref)<=1e-9))
    if parity:
        pd.DataFrame(parity).to_csv(RES/'tables/baseline_ic_parity.csv',index=False,float_format='%.17g');assert all(r['passed'] for r in parity),'BASELINE IC PARITY FAILED: stop and ask'
        ref=pd.read_csv(BASE/'results/2026-12-06_data_summary/summary_by_period.csv',float_precision='round_trip').set_index('period');descriptive=[]
        for p,old in [('dev','2021-2025'),('2026','2026-published-Jan-Nov')]+[(p,p) for p in ['P1','P2','P3','P3a','P3b','P3c']]:
            for stat,col in [('raw_events','all_events'),('qualified_events','k5s_h5_events'),('perp_share','perp_dominant_share'),('D_median','D_q50_bp')]:
                r=float(ref.loc[old,col])
                if not np.isfinite(r):continue
                v=next(z['value'] for z in rows if z['sample/period']==p and z['statistic']==stat)
                descriptive.append(dict(period=p,statistic=stat,computed=v,reference=r,delta=v-r,passed=abs(v-r)<=1e-9))
        pd.DataFrame(descriptive).to_csv(RES/'tables/baseline_descriptive_parity.csv',index=False,float_format='%.17g')
        assert all(r['passed'] for r in descriptive),'BASELINE DESCRIPTIVE PARITY FAILED: stop and ask'
    path=RES/'tables'/f'summary_{variant}.csv';assert not path.exists();pd.DataFrame(rows).to_csv(path,index=False,float_format='%.17g')
    (RES/f'summary_{variant}_metadata.json').write_text(json.dumps(dict(variant=variant,job=os.environ['SLURM_JOB_ID'],seed=SEED,reps=REPS,block_days=7)))
    if variant=='base':
        from cost import main as cost_gate
        cost_gate()
    print(variant,'summary rows',len(rows),flush=True)

if __name__=='__main__':
    assert os.environ.get('SLURM_JOB_ID')
    variant=list(VARIANTS)[1+int(os.environ['SLURM_ARRAY_TASK_ID'])] if sys.argv[1]=='variants' else sys.argv[1]
    main(variant)
