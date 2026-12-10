"""Frozen predictions only; run numerical work inside Slurm."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import ast
import hashlib
import json
import os
import time
import resource
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd

BASE = Path(_fin_config.resolve('repo', ''))
OUT = BASE/'results/2026-12-08_block_sens'
ROOT = Path(_fin_config.resolve('data', 'derived/signal_dataset_v1'))
SEED = 20261252
BLOCKS = [1, 3, 7, 14, 30]
PERIODS = {'P1': ('2021-01-01','2022-07-08'), 'P2': ('2022-07-08','2023-03-22'),
           'P3a': ('2023-03-22','2024-01-01'), 'P3b': ('2024-01-01','2025-01-01'),
           'P3c': ('2025-01-01','2026-01-01'), '2026': ('2026-01-01','2026-12-01')}
OLD = dict(zip(['P1','P2','P3a','P3b','P3c'], ['P0','P1','P2a','P2b','P2c']))
manifest = []
checks = []

def pure(rel, names, ns, replace=None):
    src = (BASE/rel).read_text()
    for a,b in (replace or {}).items(): src = src.replace(a,b)
    nodes = [n for n in ast.parse(src).body if isinstance(n,ast.FunctionDef) and n.name in names]
    assert len(nodes)==len(names)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),rel,'exec'),ns)

ns = dict(np=np,pd=pd)
pure('code/final23_models/common.py',['daily'],ns)
pure('code/regime_v9/common.py',['corr'],ns)
pure('code/rerun23_lead/common.py',['samples'],ns)
daily, corr, samples = ns['daily'], ns['corr'], ns['samples']

def read(path, cols):
    st=path.stat()
    manifest.append(dict(path=str(path),bytes=st.st_size,mtime_ns=st.st_mtime_ns))
    return pd.read_parquet(path,columns=cols)

def csv(d,name):
    p=OUT/'tables'/name
    assert not p.exists(),p
    pd.DataFrame(d).to_csv(p,index=False,float_format='%.17g')

def check(label,new,ref,kind='point',same_seed=True):
    err=abs(float(new)-float(ref))
    checks.append(dict(check=label,kind=kind,recomputed=new,reference=ref,abs_diff=err,
                       same_seed=same_seed,passed=err<=1e-9 if kind=='point' or same_seed else '',tolerance=1e-9))

def row(stat,sample,period,b,value,lo,hi,d,**extra):
    return dict(statistic=stat,sample=sample,period=period,block_days=b,value=value,lo=lo,hi=hi,
                n=len(d),observed_days=d.day.nunique(),seed=SEED,reps=9999,**extra)

def leg_moments(d,leg):
    t=f'Y_{leg}_bps'
    y=d[t+'_actual'].to_numpy(float)
    arrays=[]
    for m in ['T23','O23']:
        x=d[t+'__frozen__'+m].to_numpy(float)
        assert np.isfinite(y).all() and np.isfinite(x).all()
        arrays.extend([np.ones(len(y)),x,y,x*x,y*y,x*y])
    return daily(d,arrays)[1]

def leg_values(s):
    return np.stack([corr(*np.moveaxis(s[...,j:j+6],-1,0)) for j in [0,6]],axis=-1)

def main():
    assert os.environ.get('SLURM_JOB_ID'),'Slurm required'
    start=time.time(); legs=[]; leads=[]; gains=[]
    ledger=pd.read_csv(BASE/'paper/ledger/ledger.csv',float_precision='round_trip').set_index('id')
    for sample,months in [('2021-2025',pd.period_range('2021-01','2025-12',freq='M')),('2026',pd.period_range('2026-01','2026-11',freq='M'))]:
        frames=[]
        cols=['event_id','day','driver']+[f'Y_{leg}_bps{s}' for leg in ['cs','cp'] for s in ['_actual','__frozen__T23','__frozen__O23']]
        for month in months.astype(str):
            p=ROOT/('wf_v21_final23/tasks' if sample=='2021-2025' else 'wf_v30_oos2026/A/signal')/(month+('_h5_trees.parquet' if sample=='2021-2025' else '_h5.parquet'))
            frames.append(read(p,cols))
        d=pd.concat(frames,ignore_index=True)
        d=d[d.driver.isin(['spot_dominant','perp_dominant'])].copy()
        assert d.event_id.is_unique
        d['day']=d.day.astype(str)
        sm='dev' if sample=='2021-2025' else 'oos'
        for leg,lg in [('cs','spot'),('cp','perp')]:
            a=leg_moments(d,leg);v=leg_values(a.sum(0));ref=ledger.loc[f'p85.leg.T23.{sm}.bp.{lg}.ic']
            for b in BLOCKS:
                bs=np.concatenate([leg_values(z) for z in samples(a,5,b)])
                ci=np.quantile(bs[:,0],[.025,.975]);di=np.quantile(bs[:,0]-bs[:,1],[.025,.975])
                legs.extend([row(lg+'_tree_ic',sample,'ALL' if sm=='dev' else 'OOS2026',b,v[0],*ci,d),
                             row(lg+'_tree_minus_ols_ic',sample,'ALL' if sm=='dev' else 'OOS2026',b,v[0]-v[1],*di,d)])
                if b==7:
                    check(f'{lg}/{sample}/tree',v[0],ref.value)
                    check(f'{lg}/{sample}/diff',v[0]-v[1],ref.value-ledger.loc[f'p85.leg.O23.{sm}.bp.{lg}.ic'].value)
                    for q,new,key in [('lo',ci[0],'ci_lo'),('hi',ci[1],'ci_hi')]:check(f'{lg}/{sample}/{q}',new,ref[key],'interval',False)
        print('legs',sample,len(d),flush=True)
    del d,frames
    historical=pd.read_csv(BASE/'results/2026-12-05_rerun23_lead_stability/tables/A_period_ic_directions.csv',float_precision='round_trip')
    newref=pd.read_csv(BASE/'results/2026-12-07_lead_ic2026/tables/lead_ic_2026.csv',float_precision='round_trip')
    for group,short in [('perp_dominant','perp'),('spot_dominant','spot')]:
        for period,(lo,hi) in PERIODS.items():
            frames=[]
            months=pd.period_range(lo[:7],(pd.Timestamp(hi)-pd.Timedelta(days=1)).strftime('%Y-%m'),freq='M').astype(str)
            cols=['event_id','day']+[f'Y_{leg}_bps{s}' for leg in ['cs','cp'] for s in ['_actual','_B1s_own','_B1s']]
            for month in months:
                path=(ROOT.parent/'wf_v34_referee_pkg2/lead'/group/month/'tasks'/f'{month}_h5_main_preds.parquet' if period=='2026'
                      else ROOT/('wf_v8_perp_dom' if short=='perp' else 'wf_v8_spot_dom')/'tasks'/f'{month}_h5_main_preds.parquet')
                frames.append(read(path,cols))
            d=pd.concat(frames,ignore_index=True);d['day']=d.day.astype(str)
            d=d[d.day.ge(lo)&d.day.lt(hi)].copy()
            assert d.event_id.is_unique and np.isfinite(d[cols[2:]].to_numpy()).all()
            oldperiod=OLD.get(period)
            ref=(newref[newref.subset.eq(group)].iloc[0] if period=='2026' else historical.query("feature_set=='legacy' and version=='B' and horizon==5 and target_scale=='bps' and period_scheme=='paper5' and subset==@group and period==@oldperiod").iloc[0])
            assert len(d)==int(ref['n'])
            for b in BLOCKS:
                engine=dict(np=np,pd=pd,f23=SimpleNamespace(daily=daily),rc=SimpleNamespace(corr=corr),samples=samples)
                pure('code/rerun23_lead/ic_increment.py',['evaluate'],engine,{"['norm','bps']":"['bps']",'samples(a,h,7)':f'samples(a,h,{b})'})
                li,di=engine['evaluate'](d,5,{})
                r=di[0]
                leads.append(row(short+'_led_ic_gain_ratio','2026' if period=='2026' else '2021-2025',period,b,r['ratio'],r['ratio_ci_lo'],r['ratio_ci_hi'],d,
                                 subset=group,delta_ic_spot=r['delta_ic_spot'],delta_ic_perp=r['delta_ic_perp'],denominator_ci_contains_zero=r['ratio_denominator_ci_contains_zero'],small_sample=bool(period=='P2' and short=='perp')))
                for x in li:gains.append(dict(subset=group,period=period,block_days=b,**x))
                if b==7:
                    check(f'{short}/{period}/ratio_vs_ledger',r['ratio'],ledger.loc[f'p87.ic.{short}.{period}.ratio'].value)
                    for col in ['delta_ic_spot','delta_ic_perp','ratio']:check(f'{short}/{period}/{col}',r[col],ref[col])
                    for col in ['ratio_ci_lo','ratio_ci_hi']:check(f'{short}/{period}/{col}',r[col],ref[col],'interval',period!='2026')
            print('lead',group,period,len(d),flush=True)
    csv(legs,'block_leg_metrics.csv');csv(leads,'block_lead_ratio_ic.csv');csv(gains,'block_lead_gain_levels.csv');csv(checks,'reconciliation.csv')
    for rec in manifest:
        st=Path(rec['path']).stat()
        assert st.st_size==rec['bytes'] and st.st_mtime_ns==rec['mtime_ns']
    csv(pd.DataFrame(manifest).drop_duplicates(),'input_manifest.csv')
    assert all(r['passed'] for r in checks if r['passed']!='')
    audit=dict(job=os.environ['SLURM_JOB_ID'],seed=SEED,reps=9999,blocks=BLOCKS,elapsed_seconds=time.time()-start,maxrss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
               source_sha256={p:hashlib.sha256((BASE/p).read_bytes()).hexdigest() for p in ['code/final23_models/common.py','code/regime_v9/common.py','code/rerun23_lead/common.py','code/rerun23_lead/ic_increment.py','code/block_sens/compute.py']})
    (OUT/'audit.json').write_text(json.dumps(audit,indent=2))

if __name__=='__main__':main()
