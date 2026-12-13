"""Read-only gap audit; apply existing frozen OLS coefficients, never fit."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import os,json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from compute import ROOT,OUT,GROUPS,load,read,save,SOURCES
assert os.environ.get('SLURM_JOB_ID')
months=pd.period_range('2021-01','2023-12',freq='M').astype(str).tolist()
audit=[];gaps=[];copies=[]
for m in months:
    tree,_=load(m)
    for g in GROUPS:
        folder='wf_v8_spot_dom' if g=='spot_dominant' else 'wf_v8_perp_dom'
        path=ROOT/folder/'tasks'/f'{m}_h5_main_preds.parquet';p=read(path)
        z=tree[tree.driver.eq(g)];missing=set(z.event_id)-set(p.event_id);extra=set(p.event_id)-set(z.event_id)
        audit.append(dict(month=m,group=g,tree_n=len(z),ols_n=len(p),missing_n=len(missing),extra_n=len(extra),exact_set=not missing and not extra))
        for event in sorted(missing):gaps.append(dict(month=m,group=g,event_id=event,kind='missing'))
        for event in sorted(extra):gaps.append(dict(month=m,group=g,event_id=event,kind='extra'))
save(pd.DataFrame(audit),'E_gap_audit.csv');save(pd.DataFrame(gaps),'E_missing_events.csv')
print('GAPS',gaps,flush=True)
# Search existing same-month copies without loading unrelated large event data.
candidates=sorted(ROOT.glob('wf_v*/**/2021-05_h5_main_preds.parquet'))
for candidate in candidates:
    if 'wf_v8_perp_dom' in str(candidate):continue
    import pyarrow.parquet as pq
    schema=pq.read_schema(candidate).names
    if not {'event_id','Y_cs_bps_B1s_own','Y_cs_bps_B1s'}<=set(schema):continue
    copies.append(dict(path=str(candidate),columns=','.join(schema)))
save(pd.DataFrame(copies),'E_existing_copy_candidates.csv')
target=[r for r in gaps if r['month']=='2021-05' and r['group']=='perp_dominant' and r['kind']=='missing']
assert len(target)==1,target
event=target[0]['event_id'];m='2021-05';group='perp_dominant'
rawcols=['event_id','month','start','sign','driver']
lagcols=['event_id','hist_ok_h1','hist_ok_h5','ys_h5']+[f'{a}{j}_h1' for a in 'sp' for j in range(1,6)]
train=pd.period_range('2020-05','2021-04',freq='M').astype(str).tolist()
raw=pd.concat([read(ROOT/'dev'/f'{mo}.parquet',rawcols) for mo in train+[m]],ignore_index=True)
lag=pd.concat([read(ROOT/'lags_v4/K5'/f'{mo}.parquet',lagcols) for mo in train+[m]],ignore_index=True)
e=raw.merge(lag,on='event_id',validate='one_to_one');intr=e.month.isin(train)&e.start.le(e.loc[e.month.isin(train),'start'].max()-3600)
istr=intr&e.hist_ok_h1.astype(bool)&e.hist_ok_h5.astype(bool)&e.driver.eq(group)
test=e[e.month.eq(m)&e.driver.eq(group)].copy();old=read(ROOT/'wf_v8_perp_dom/tasks/2021-05_h5_main_preds.parquet')
test=test[test.event_id.isin(set(old.event_id)|{event})].copy()
coefpath=ROOT/'wf_v8_perp_dom/tasks/2021-05_h5_coef.csv';coefs=pd.read_csv(coefpath)
SOURCES.append(dict(path=str(coefpath),bytes=coefpath.stat().st_size,mtime_ns=coefpath.stat().st_mtime_ns))
terms={};params=[]
for a in 'sp':
    for j in range(1,6):
        term=f'{a}{j}_1s';column=f'{a}{j}_h1';v=e.loc[istr,column].to_numpy(float)*e.loc[istr,'sign'].to_numpy()
        assert np.isfinite(v).all()
        lo,hi=np.quantile(v,[.005,.995]);clipped=np.clip(v,lo,hi);mu=clipped.mean();sd=clipped.std() or 1.
        terms[term]=(np.clip(test[column].to_numpy(float)*test.sign.to_numpy(),lo,hi)-mu)/sd
        params.append(dict(term=term,lo=lo,hi=hi,mean=mu,sd=sd,n_train=int(istr.sum())))
save(pd.DataFrame(params),'E_frozen_preprocessing_reconstruction.csv')
reconstructed={}
checks=[]
for layer in ['B1s_own','B1s']:
    c=coefs[(coefs.rule=='main')&(coefs.target=='Y_cs_bps')&(coefs.layer==layer)]
    names=c.term.tolist();X=np.column_stack([np.ones(len(test)) if t=='intercept' else terms[t] for t in names]);pred=(X@c.coef.to_numpy()).astype('float32')
    reconstructed[layer]=pd.Series(pred,index=test.event_id)
    q=reconstructed[layer].reindex(old.event_id).to_numpy();original=old['Y_cs_bps_'+layer].to_numpy()
    checks.append(dict(layer=layer,n_existing=len(old),max_abs_reconstructed_diff=float(abs(q.astype(float)-original).max()),bitwise_reconstruction_equal=bool(np.array_equal(q,original)),within_float32_ulp_or_analytic=bool(np.all(np.abs(q.astype(float)-original.astype(float))<=1e-9+1e-8*np.abs(original.astype(float))+np.spacing(np.abs(original).astype(np.float32)).astype(float)))))
missing=test[test.event_id.eq(event)];assert len(missing)==1
row=dict(event_id=event,month=m,group=group,day=pd.to_datetime(int(missing.start.iloc[0]),unit='s',utc=True).strftime('%Y-%m-%d'),hist_ok_h1=bool(missing.hist_ok_h1.iloc[0]),hist_ok_h5=bool(missing.hist_ok_h5.iloc[0]),Y_cs_bps_actual=np.float32(missing.sign.iloc[0]*missing.ys_h5.iloc[0]),Y_cs_bps_L0=old.Y_cs_bps_L0.iloc[0])
for layer in ['B1s_own','B1s']:row['Y_cs_bps_'+layer]=reconstructed[layer].loc[event]
assert np.isfinite([row[c] for c in ['Y_cs_bps_actual','Y_cs_bps_L0','Y_cs_bps_B1s_own','Y_cs_bps_B1s']]).all()
# Only the missing row is saved. Existing predictions are never overwritten/replaced.
save(pd.DataFrame([row]),'E_recovered_event.csv');save(pd.DataFrame(checks),'E_frozen_coefficient_checks.csv')
print('RECOVERY',row,checks,flush=True)
with (OUT/'E_diagnostic_manifest.json').open('x') as f:json.dump(dict(job_id=os.environ['SLURM_JOB_ID'],sources=SOURCES,gaps=gaps,coefficient_sha256=hashlib.sha256(coefpath.read_bytes()).hexdigest(),no_model_fit=True),f,indent=2)
