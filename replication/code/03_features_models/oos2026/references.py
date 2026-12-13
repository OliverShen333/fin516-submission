"""Frozen aggregate-only development references, authorized by coordinator.

Generate only in pseudo2025. Formal mode verifies every manifest hash before
reading references; no historical event file is opened by this module then.
"""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import hashlib,json,os
from pathlib import Path
import numpy as np
import pandas as pd
from safety import BASE,ROOT,RESULT,COMMIT,months_between,audit,validate
from metrics import moments,daily,values,weights,role_arrays

REFERENCE=BASE/'results/2026-12-06_oos2026_run/reference'

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def verify():
    p=REFERENCE/'manifest.json'
    if not p.is_file():raise ValueError('DENIED: frozen aggregate-reference manifest missing')
    manifest=json.loads(p.read_text())
    if manifest['protocol_commit']!=COMMIT or manifest['generated_sample']!='pseudo2025':raise ValueError('DENIED: reference provenance mismatch')
    for name,expected in manifest['sha256'].items():
        path=REFERENCE/name
        if Path(name).name!=name or sha(path)!=expected:raise ValueError('DENIED: frozen-reference SHA256 mismatch: '+name)
    return manifest

def ensure(args):
    if (REFERENCE/'manifest.json').exists():
        manifest=verify()
        if (REFERENCE/'subset_daily.parquet').exists():return manifest
        if args.sample!='pseudo2025':raise ValueError('DENIED: extended aggregate references missing')
        enrich(args)
        return verify()
    if args.sample!='pseudo2025':raise ValueError('DENIED: references may only be generated in pseudo2025')
    REFERENCE.mkdir(parents=True,exist_ok=True);parts=[]
    from consistency import read_signal
    periods={'P2a':months_between('2023-03','2023-12'),'P2b':months_between('2024-01','2024-12'),'P2c':months_between('2025-01','2025-12')}
    cuts=[]
    for period,months in periods.items():
        for h in [1,5]:
            df=read_signal(args,months,h,reference=True)
            if period=='P2a':df=df[df.day.astype(str)>='2023-03-22']
            if period=='P2c':cuts.append(dict(h=h,cut1=np.quantile(df.D,1/3),cut2=np.quantile(df.D,2/3)))
            for driver in ['combined','spot_dominant','perp_dominant','balanced']:
                mask=df.driver.isin(['spot_dominant','perp_dominant']) if driver=='combined' else df.driver==driver
                d=df[mask]
                roles=['spot_leg','perp_leg'] if driver=='balanced' else ['leading','following']
                for role in roles:
                    for scale in ['bps','norm']:
                        y=role_arrays(d,role,scale);l=role_arrays(d,role,scale,'L0')
                        for model in ['O23','T23','N23']:
                            days,a=daily(d,moments(y,role_arrays(d,role,scale,model),l))
                            t=pd.DataFrame(a,columns=[f'v{i}' for i in range(19)])
                            t['day']=days;t['period']=period;t['horizon']=h;t['driver']=driver;t['role']=role;t['scale']=scale;t['model']=model;parts.append(t)
    pd.concat(parts,ignore_index=True).to_parquet(REFERENCE/'daily_sufficient.parquet',index=False)
    pd.DataFrame(cuts).to_csv(REFERENCE/'D_cutpoints.csv',index=False)
    for name in ['monthly_metrics.csv','stability.csv']:
        df=pd.read_csv(BASE/'results/2026-12-05_final23_models/tables'/name)
        df=df[df.model.isin(['O23','T23','N23'])&df.period.isin(['P2a','P2b','P2c'])]
        df.to_csv(REFERENCE/name,index=False)
    (REFERENCE/'composition_config.json').write_text((BASE/'results/2026-12-02_regime_variation/composition_config.json').read_text())
    coeff=pd.read_csv(BASE/'results/2026-12-05_final23_diag/tables/all_coefficients.csv')
    coeff.to_csv(REFERENCE/'development_coefficients.csv',index=False)
    manifest=dict(protocol_commit=COMMIT,generated_sample='pseudo2025',generation_job=os.environ.get('SLURM_JOB_ID'),aggregate_only=True,columns_description='daily sums of 19 metric sufficient statistics; month metric tables; D tertile cuts; no event IDs/features/returns',sha256={p.name:sha(p) for p in sorted(REFERENCE.iterdir()) if p.is_file()})
    (REFERENCE/'manifest.json').write_text(json.dumps(manifest,indent=2))
    enrich(args)
    return verify()

def enrich(args):
    """Add subset and composition day-cell summaries before formal freezing."""
    if args.sample!='pseudo2025':raise ValueError('DENIED: reference generation requires pseudo2025')
    from consistency import read_signal
    from composition import activity,cells
    months=months_between('2025-01','2025-12');parts=[];comp=[]
    cfg=json.loads((REFERENCE/'composition_config.json').read_text())
    for h in [1,5]:
        df=read_signal(args,months,h,reference=True)
        cuts=np.quantile(df.D,[1/3,2/3]);lab=np.searchsorted(cuts,df.D.to_numpy(),side='right')
        groups=[('D_tertile_'+str(j+1),(lab==j)&df.driver.isin(['spot_dominant','perp_dominant']).to_numpy()) for j in range(3)]
        for driver,mask in groups:
            d=df[mask]
            for role in ['leading','following']:
                for scale in ['norm','bps']:
                    y=role_arrays(d,role,scale);l=role_arrays(d,role,scale,'L0')
                    for model in ['O23','T23','N23']:
                        days,a=daily(d,moments(y,role_arrays(d,role,scale,model),l))
                        t=pd.DataFrame(a,columns=[f'v{i}' for i in range(19)]);t['day']=days;t['period']='P2c';t['horizon']=h;t['driver']=driver;t['role']=role;t['scale']=scale;t['model']=model;parts.append(t)
        if h==5:
            d=activity(args,df,months,'reference_composition_P2c');c=cells(d,cfg)
            for scale in ['bps','norm']:
                name='Y_cs_'+scale;y=d[name+'_actual'].to_numpy();p=d[name+'__frozen__O23'].to_numpy();l=d[name+'_L0'].to_numpy()
                z=pd.DataFrame(dict(day=d.day.astype(str),cell=c,n=1,se=(y-p)**2,st=(y-l)**2)).groupby(['day','cell'],as_index=False).sum();z['target']=name;comp.append(z)
    pd.concat(parts,ignore_index=True).to_parquet(REFERENCE/'subset_daily.parquet',index=False)
    pd.concat(comp,ignore_index=True).to_parquet(REFERENCE/'composition_daily.parquet',index=False)
    m=json.loads((REFERENCE/'manifest.json').read_text());m['enrichment_job']=os.environ.get('SLURM_JOB_ID');m['sha256']={p.name:sha(p) for p in sorted(REFERENCE.iterdir()) if p.is_file() and p.name!='manifest.json'}
    (REFERENCE/'manifest.json').write_text(json.dumps(m,indent=2))

def subset_rows(period,h):
    verify();d=pd.read_parquet(REFERENCE/'subset_daily.parquet',filters=[('period','==',period),('horizon','==',h)]);rows=[]
    for key,g in d.groupby(['driver','role','scale','model']):
        for month,sub in [('ALL',g)]+list(g.groupby(g.day.str[:7])):
            a=sub.sort_values('day')[[f'v{i}' for i in range(19)]].to_numpy();p=values(a.sum(0));b=values(weights(len(a),h,7 if month=='ALL' else 3)@a);lo,hi=np.quantile(b,[.025,.975],axis=0)
            row=dict(zip(['driver','role','scale','model'],key),protocol='reference',month=month,horizon=h,n=int(a[:,0].sum()))
            from metrics import NAMES
            for j,name in enumerate(NAMES):row.update({name:p[j],name+'_lo':lo[j],name+'_hi':hi[j]})
            rows.append(row)
    return rows

def cell(meta,period,h):
    verify()
    filters=[('period','==',period),('horizon','==',h)]+[(key,'==',meta[key]) for key in ['driver','role','scale','model']]
    d=pd.read_parquet(REFERENCE/'daily_sufficient.parquet',filters=filters).sort_values('day')
    if len(d)==0:return None,None
    a=d[[f'v{i}' for i in range(19)]].to_numpy();p=values(a.sum(0));bs=values(weights(len(a),h,7,20261206+h*10+1)@a)
    return p,bs

if __name__ == '__main__':
    from safety import parser, authorize
    p=parser(__doc__)
    p.set_defaults(sample='pseudo2025', months=','.join(months_between('2025-01','2025-12')),
                   output=ROOT/'wf_v30_oos2026/reference_inputs',
                   result=BASE/'results/2026-12-06_oos2026_run')
    ensure(authorize(p.parse_args(),training=False))
