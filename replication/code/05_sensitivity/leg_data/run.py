"""Read-only frozen-prediction evaluation; numerical entrypoints require Slurm."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
from pathlib import Path
import os, sys, json, time, resource, subprocess, hashlib
import numpy as np
import pandas as pd

BASE = Path(_fin_config.resolve('repo', ''))
OUT = BASE/'results/2026-12-08_leg_data'
ROOT = Path(_fin_config.resolve('data', 'derived/signal_dataset_v1'))
sys.path.insert(0, str(BASE/'code/final23_models'))
from evaluate import moments, metrics, METRICS, role_arrays
from common import daily

MONTHS = pd.period_range('2021-01','2026-11',freq='M').astype(str).tolist()
MODELS = ['O23','T23','N23']
PERIODS = {'ALL':('2021-01-01','2026-01-01'),
           'P1':('2021-01-01','2022-07-08'),
           'P2':('2022-07-08','2023-03-22'),
           'P3':('2023-03-22','2026-01-01'),
           'P3a':('2023-03-22','2024-01-01'),
           'P3b':('2024-01-01','2025-01-01'),
           'P3c':('2025-01-01','2026-01-01'),
           'OOS2026':('2026-01-01','2026-12-01')}
OLD_PERIOD = {'ALL':'ALL','P1':'P0','P2':'P1','P3a':'P2a','P3b':'P2b','P3c':'P2c'}
LEGS = {'spot_leg':'cs','perp_leg':'cp'}
COLS = [m+s for m in METRICS for s in ['', '_lo', '_hi']]

def quota():
    used=int(subprocess.check_output(['du','-sx','-B1',_fin_config.resolve('user', '')]).split()[0])
    assert used<=9*1024**3, f'HOME ABOVE 9 GiB: {used}; STOP'
    return used

def readcsv(p): return pd.read_csv(p,float_precision='round_trip',dtype={'sample':str})
def save(d,p): d.to_csv(OUT/p,index=False,float_format='%.17g')

def load(months,nn=True):
    parts=[]; manifests=[]
    for month in months:
        old=month<'2026'
        p=ROOT/('wf_v21_final23/tasks' if old else 'wf_v30_oos2026/A/signal')/(month+('_h5_trees.parquet' if old else '_h5.parquet'))
        d=pd.read_parquet(p)
        manifests.append(dict(path=str(p),bytes=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns))
        if old and nn:
            p=ROOT/'wf_v21_final23/tasks'/(month+'_h5_mlp.parquet')
            x=pd.read_parquet(p)
            assert np.array_equal(d.event_id,x.event_id)
            for leg in LEGS.values():
                for scale in ['bps','norm']:
                    d[f'Y_{leg}_{scale}__frozen__N23']=x[f'Y_{leg}_{scale}__mlp'].to_numpy()
            manifests.append(dict(path=str(p),bytes=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns))
        d=d[d.driver.isin(['spot_dominant','perp_dominant'])].copy()
        d['day']=d.day.astype(str)
        for leg in LEGS.values():
            for scale in ['bps','norm']:
                target=f'Y_{leg}_{scale}'
                assert np.isfinite(d[[target+'_actual',target+'_L0']+[target+'__frozen__'+m for m in (MODELS if nn else MODELS[:2])]]).all().all()
        parts.append(d)
    d=pd.concat(parts,ignore_index=True)
    assert d.event_id.is_unique
    return d,manifests

def arrays(d,role,scale,model=None):
    suffix='_actual' if model is None else '_L0' if model=='L0' else '__frozen__'+model
    return d[f'Y_{LEGS[role]}_{scale}'+suffix].to_numpy(float)

def bootstrap(a,block,seed):
    """Same ordered moving-day draws as final23; prefix sums bound memory."""
    nd=len(a);b=min(block,nd);nb=(nd+b-1)//b;rem=nd-(nb-1)*b
    pref=np.vstack([np.zeros((1,a.shape[1])),np.cumsum(a,axis=0)])
    full=pref[b:]-pref[:-b];tail=pref[rem:]-pref[:-rem]
    rng=np.random.default_rng(seed)
    for k in range(0,9999,128):
        st=rng.integers(0,nd-b+1,(min(128,9999-k),nb))
        yield full[st[:,:-1]].sum(1)+tail[st[:,-1]]

def estimate(d,y,x,l0,block,seed):
    days,a=daily(d,moments(y,x,l0));pt=metrics(a.sum(0))
    bs=np.concatenate([metrics(s) for s in bootstrap(a,block,seed)])
    lo,hi=np.nanquantile(bs,[.025,.975],axis=0)
    r=dict(n=len(d),days=len(days),block_days=block,reps=9999,seed=seed,sse=float(a[:,11].sum()))
    for j,m in enumerate(METRICS):r.update({m:float(pt[j]),m+'_lo':float(lo[j]),m+'_hi':float(hi[j])})
    return r

def metadata(d,role,scale,model,period,driver='combined',month='ALL'):
    sample='2026' if period=='OOS2026' or month>='2026-01' and month!='ALL' else '2021-2025'
    return dict(sample=sample,period=period,month=month,horizon=5,driver=driver,role=role,leg='spot' if role=='spot_leg' else 'perp',scale=scale,model=model,small_sample=bool(period=='P2' and driver=='perp_dominant'),ic_method='pooled',quintile_spread_unit='bp' if scale=='bps' else 'return / D')

def check_values(checks,kind,meta,computed,ref,fields=COLS,tol=1e-10):
    for field in fields:
        a=float(computed[field]); b=float(ref[field]);
        checks.append(dict(check=kind,**meta,metric=field,computed=a,reference=b,delta=a-b,bitwise_equal=bool(a==b),passed=bool(abs(a-b)<tol or np.isnan(a) and np.isnan(b))))

def main_task(k):
    t=time.time();home_before=quota();rows=[];two=[];checks=[];identities=[]
    legacy=readcsv(BASE/'results/2026-12-05_final23_models/tables/legs_metrics.csv')
    sc=readcsv(BASE/'results/2026-12-08_scale_diag/tables/two_by_two_IC.csv')
    role_oos=readcsv(BASE/'results/2026-12-06_oos2026_run/tables/pooled_metrics.csv')
    # Tasks 0..70: complete calendar month, tasks 71..78: pooled periods.
    if k<len(MONTHS):
        month=MONTHS[k];d,manifest=load([month],False)
        period='OOS2026' if month>='2026' else 'calendar_month'
        for role in LEGS:
            for scale in ['bps','norm']:
                for model in MODELS[:2]:
                    meta=metadata(d,role,scale,model,period,month=month)
                    r=estimate(d,arrays(d,role,scale),arrays(d,role,scale,model),arrays(d,role,scale,'L0'),3,20261256 if month>='2026' else 20261554)
                    rows.append(dict(**meta,**r,source='frozen event predictions; full calendar month'))
        name='month_'+month
    else:
        period=list(PERIODS)[k-len(MONTHS)];lo,hi=PERIODS[period]
        months=[m for m in MONTHS if m+'-01'<hi and m>=lo[:7]]
        d,manifest=load(months);d=d[d.day.ge(lo)&d.day.lt(hi)].reset_index(drop=True)
        if period=='ALL':assert len(d)==1549010
        for role in LEGS:
            for scale in ['bps','norm']:
                for model in MODELS:
                    meta=metadata(d,role,scale,model,period)
                    r=estimate(d,arrays(d,role,scale),arrays(d,role,scale,model),arrays(d,role,scale,'L0'),7,20261256 if period=='OOS2026' else 20261554)
                    if period in OLD_PERIOD:
                        ref=legacy[legacy.horizon.eq(5)&legacy.period.eq(OLD_PERIOD[period])&legacy.role.eq(role)&legacy.scale.eq(scale)&legacy.model.eq(model)].iloc[0]
                        assert len(d)==int(ref.n)
                        check_values(checks,'legacy_event_recalculation',meta,r,ref)
                        # Preserve source binary64 values; independently check recalculation.
                        for field in COLS+['n','block_days','reps','seed','sse']:r[field]=ref[field]
                        r['source']='legs_metrics.csv exact copy'
                    else:r['source']='frozen event predictions; protocol A' if period=='OOS2026' else 'frozen event predictions; event-pooled P3'
                    rows.append(dict(**meta,**r))
        if period in ['ALL','P1','P2','P3','OOS2026']:
            for driver in ['spot_dominant','perp_dominant']:
                q=d[d.driver.eq(driver)].reset_index(drop=True)
                for role in LEGS:
                    mapped='leading' if (role=='spot_leg')==(driver=='spot_dominant') else 'following'
                    for scale in ['bps','norm']:
                        for model in MODELS[:2]:
                            meta=metadata(q,role,scale,model,period,driver)
                            y=arrays(q,role,scale);x=arrays(q,role,scale,model);l0=arrays(q,role,scale,'L0')
                            ry=role_arrays(q,mapped,scale);rx=role_arrays(q,mapped,scale,model)
                            identities.append(dict(**meta,mapped_role=mapped,n=len(q),actual_array_equal=np.array_equal(y,ry),prediction_array_equal=np.array_equal(x,rx),ic_difference=np.corrcoef(x,y)[0,1]-np.corrcoef(rx,ry)[0,1],passed=np.array_equal(y,ry) and np.array_equal(x,rx)))
                            r=estimate(q,y,x,l0,7,20261554)
                            ref=sc[sc.period.eq(period)&sc.driver.eq(driver)&sc.role.eq(mapped)&sc.model.eq(model)&sc.scale.eq(scale)&sc.ic_method.eq('pooled')]
                            assert len(ref)==1
                            ref=ref.iloc[0]
                            assert len(q)==int(ref.n)
                            check_values(checks,'scale_two_by_two_recalculation',meta,r,ref,['ic','ic_lo','ic_hi'])
                            for field in ['ic','ic_lo','ic_hi']:r[field]=ref[field]
                            r['source']='two_by_two_IC.csv exact IC copy; event R2'
                            two.append(dict(**meta,**r))
                            if period=='OOS2026':
                                # Original protocol A role outputs on the identical driver subset.
                                rr=estimate(q,y,x,l0,7,20261256)
                                ref=role_oos[role_oos.horizon.eq(5)&role_oos.driver.eq(driver)&role_oos.role.eq(mapped)&role_oos.model.eq(model)&role_oos.scale.eq(scale)].iloc[0]
                                assert len(q)==int(ref.n)
                                check_values(checks,'oos2026_role_mapping_recalculation',meta,rr,ref)
            if period=='OOS2026':
                q=d
                for role in ['leading','following']:
                    for scale in ['bps','norm']:
                        for model in MODELS:
                            meta=dict(period=period,role=role,scale=scale,model=model,driver='combined')
                            rr=estimate(q,role_arrays(q,role,scale),role_arrays(q,role,scale,model),role_arrays(q,role,scale,'L0'),7,20261256)
                            ref=role_oos[role_oos.horizon.eq(5)&role_oos.driver.eq('combined')&role_oos.role.eq(role)&role_oos.model.eq(model)&role_oos.scale.eq(scale)].iloc[0]
                            assert len(q)==int(ref.n)
                            check_values(checks,'oos2026_combined_roles',meta,rr,ref)
        name='period_'+period
    save(pd.DataFrame(rows),'parts/'+name+'.csv')
    if two:save(pd.DataFrame(two),'parts/two_'+period+'.csv')
    if checks:save(pd.DataFrame(checks),'checks/recalculate_'+name+'.csv')
    if identities:save(pd.DataFrame(identities),'checks/identity_'+name+'.csv')
    save(pd.DataFrame(manifest),'checks/inputs_'+name+'.csv')
    (OUT/'checks'/('timing_'+name+'.json')).write_text(json.dumps(dict(seconds=time.time()-t,maxrss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,job=os.environ['SLURM_JOB_ID'],array_task=k,n=len(d),home_before=home_before,home_after=quota())))
    print(name,len(d),len(rows),round(time.time()-t,2),flush=True)
    assert all(c['passed'] for c in checks)
    assert all(c['passed'] for c in identities)

if __name__=='__main__':
    assert os.environ.get('SLURM_JOB_ID'),'Slurm required'
    main_task(int(os.environ['SLURM_ARRAY_TASK_ID']))
