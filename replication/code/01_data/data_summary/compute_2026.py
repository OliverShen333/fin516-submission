"""Authorized 2026 extension; existing derivative sources remain read-only."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
from pathlib import Path
import csv, hashlib, io, json, os, time
import numpy as np
import pandas as pd

OUT=_fin_config.RESULTS_DIR/'2026-12-06_data_summary'
BASE=_fin_config.REPO_DIR
DER=Path(_fin_config.resolve('data', 'derived'))
SIG=DER/'signal_dataset_v1'; WF=SIG/'wf_v30_oos2026'
MONTHS=[f'2026-{m:02}' for m in range(1,12)]
inputs=[];checks=[];monthly=[];trace=[];bases=[];ev=[];raw_n=0
t0=time.time()
preserved=['summary_by_period.csv','monthly_coverage.csv','source_cells.csv','input_files.csv','reconciliation.csv','verification.csv','compute.py','compute.sbatch','verify.py','verify.sbatch','run_metadata.json','verification_metadata.json','coverage_source_rows.csv']
hashes={p:hashlib.sha256((OUT/p).read_bytes()).hexdigest() for p in preserved}
oldbytes=(OUT/'summary_by_period.csv').read_bytes()
def read(path,cols):
 assert path.stem[:7] in MONTHS,str(path)
 stat=path.stat();d=pd.read_parquet(path,columns=cols)
 inputs.append(dict(path=str(path),columns='|'.join(cols),rows=len(d),bytes=stat.st_size,mtime_ns=stat.st_mtime_ns))
 return d
def ck(name,a,b,scope='',tol=1e-9):
 checks.append(dict(check=name,scope=scope,computed=a,reference=b,difference=float(a)-float(b),pass_check=bool(abs(a-b)<=tol)))
def q(a,ps):
 a=np.asarray(a,float);return np.quantile(a[np.isfinite(a)],ps,method='linear')
eventcols=['event_id','month','day','start','driver','D','sigma0','formation_seconds','spot_push_bps','perp_push_bps','initial_deviation_bps']
counts={k:0 for k in ['calendar_seconds','both_vwap_seconds','spot_only_seconds','perp_only_seconds','neither_vwap_seconds','eligible_seconds']}
prep_path=BASE/'results/2026-12-06_oos2026_run/tables/preparation_structure.csv'
published=pd.read_csv(prep_path).set_index('month')
for mo in MONTHS:
 print('READ',mo,flush=True)
 fp=DER/'stage2_rms_full_v1/features'/f'{mo}.parquet'
 f=read(fp,['clock','spot','perp','basis','eligible2']);cl=f.clock.to_numpy()
 left=pd.Timestamp(mo+'-01',tz='UTC');right=left+pd.offsets.MonthBegin();lo=int(left.timestamp());hi=int(right.timestamp())
 assert len(f)==hi-lo and cl[0]==lo+1 and cl[-1]==hi and np.all(np.diff(cl)==1)
 s=np.isfinite(f.spot.to_numpy());p=np.isfinite(f.perp.to_numpy());both=s&p;elig=f.eligible2.to_numpy(bool)
 assert np.all(~elig|both)
 ck('finite_basis_equals_both',int(np.isfinite(f.basis).sum()),int(both.sum()),mo)
 vals=dict(calendar_seconds=len(f),both_vwap_seconds=int(both.sum()),spot_only_seconds=int((s&~p).sum()),perp_only_seconds=int((p&~s).sum()),neither_vwap_seconds=int((~s&~p).sum()),eligible_seconds=int(elig.sum()))
 for k,v in vals.items():counts[k]+=v
 monthly.append(dict(month=mo,calendar_seconds=len(f),both_vwap_seconds=vals['both_vwap_seconds'],share=vals['both_vwap_seconds']/len(f)))
 trace.append(dict(month=mo,path=str(fp),source_rows=f'all rows; row_index_zero_based=0..{len(f)-1}; clock-1 in [{lo},{hi})',**vals))
 validation=fp.with_name(mo+'_validation.json')
 if validation.exists():
  v=json.loads(validation.read_text())
  for a,b in [('calendar_seconds','calendar_n'),('both_vwap_seconds','raw_pair_available'),('eligible_seconds','eligible2')]:ck('feature_validation_'+a,vals[a],v[b],mo)
 bases.append(f.basis.to_numpy()[both].copy());del f
 e=read(SIG/'lockbox_2026'/f'{mo}.parquet',eventcols);raw_n+=len(e)
 assert e.event_id.is_unique and (e.month==mo).all()
 assert ((e.start-1>=lo)&(e.start-1<hi)).all()
 l=read(WF/'lags/K5'/f'{mo}.parquet',['event_id','hist_ok_h1'])
 z=e.merge(l,on='event_id',how='left',validate='one_to_one');assert len(z)==len(e) and z.hist_ok_h1.notna().all()
 cutoff=int(pd.Timestamp('2026-12-01',tz='UTC').timestamp())-1
 z=z[z.hist_ok_h1.to_numpy(bool)&(z.start+5<=cutoff)].copy()
 prepared=read(WF/'prepared/cache'/f'{mo}.parquet',['event_id'])
 ck('event_id_membership_vs_prepared',len(set(z.event_id)^set(prepared.event_id)),0,mo)
 ck('all_events_vs_published',len(e),int(published.loc[mo,'raw_rows']),mo)
 ck('signals_vs_published',len(z),int(published.loc[mo,'prepared_rows']),mo)
 ck('D_vs_initial_deviation_max_abs',float(np.max(abs(z.D-z.initial_deviation_bps))),0,mo,tol=1e-8)
 ev.append(z.drop(columns='hist_ok_h1'))
g=pd.concat(ev,ignore_index=True);assert g.event_id.is_unique
d=dict(period='2026-Jan-Nov',start_utc='2026-01-01',end_utc_exclusive='2026-12-01',old_period='',sample='K5S h5 2026 Jan-Nov events; authorized derivative data',**counts)
for name in ['both_vwap','spot_only','perp_only','neither_vwap']:d[name+'_share']=d[name+'_seconds']/d['calendar_seconds']
d['all_events']=raw_n;d['k5s_h5_events']=len(g)
for driver in ['perp_dominant','spot_dominant','balanced']:
 d[driver+'_events']=int((g.driver==driver).sum());d[driver+'_share']=d[driver+'_events']/len(g)
for k,v in zip(['D_q50_bp','D_q90_bp','D_q99_bp'],q(g.D,[.5,.9,.99])):d[k]=v
d['sigma0_q50_bp']=q(g.sigma0,[.5])[0]
bb=np.concatenate(bases)
for k,v in zip(['basis_q10_bp','basis_q50_bp','basis_q90_bp'],q(bb,[.1,.5,.9])):d[k]=v
d['formation_valid_events']=int(np.isfinite(g.formation_seconds).sum())
d['formation_seconds_q50'],d['formation_seconds_q90']=q(g.formation_seconds,[.5,.9])
d['formation_le1_share']=float((g.loc[np.isfinite(g.formation_seconds),'formation_seconds']<=1).mean())
sp=g.spot_push_bps.to_numpy();pp=g.perp_push_bps.to_numpy();total=sp+pp
valid=np.isfinite(sp)&np.isfinite(pp)&(total!=0);d['push_share_valid_events']=int(valid.sum())
d['larger_signed_push_share_q50']=q(np.maximum(sp[valid],pp[valid])/total[valid],[.5])[0]
positive=np.maximum(sp,0)+np.maximum(pp,0);valid=np.isfinite(positive)&(positive>0)
d['larger_positive_push_share_q50']=q(np.maximum(sp[valid],pp[valid])/positive[valid],[.5])[0]
valid=np.isfinite(total)&np.isfinite(g.initial_deviation_bps)&(g.initial_deviation_bps>0);ratio=total[valid]/g.initial_deviation_bps.to_numpy()[valid]
d['push_D_valid_events']=int(valid.sum());d['sum_signed_push_over_D_q50']=q(ratio,[.5])[0]
d['sum_signed_push_over_D_in_08_12_share']=float(((ratio>=.8)&(ratio<=1.2)).mean())
d['nonpositive_push_sum_events']=int((np.isfinite(total)&(total<=0)).sum());d['D_sigma_formation_denominator']=len(g)
for k,v in [('all_events',345468),('k5s_h5_events',345150),('perp_dominant_events',279055),('spot_dominant_events',63310),('balanced_events',2785)]:ck('published_2026_'+k,d[k],v)
comp_path=BASE/'results/2026-12-06_oos2026_desc/tables/oos2026/composition.csv'
comp=pd.read_csv(comp_path);comp=comp[comp['sample']=='overall']
for _,r in comp.iterrows():ck('published_share_'+r.driver,d[r.driver+'_share'],r['share'])
ck('calendar_seconds_exact',d['calendar_seconds'],int((pd.Timestamp('2026-12-01')-pd.Timestamp('2026-01-01')).total_seconds()))
ck('availability_partition',sum(d[x+'_seconds'] for x in ['both_vwap','spot_only','perp_only','neither_vwap']),d['calendar_seconds'])
ck('driver_partition',sum(d[x+'_events'] for x in ['perp_dominant','spot_dominant','balanced']),d['k5s_h5_events'])
provenance=[]
for k,v in d.items():
 if k in ['period','start_utc','end_utc_exclusive','old_period','sample']:continue
 seconds=k in counts or k in ['both_vwap_share','spot_only_share','perp_only_share','neither_vwap_share'] or k.startswith('basis_')
 provenance.append(dict(output='summary_by_period_v2.csv',row_key=d['period'],column=k,value=v,source=str(DER/'stage2_rms_full_v1/features/<2026-01..2026-11>.parquet') if seconds else str(SIG/'lockbox_2026/<2026-01..2026-11>.parquet'),source_row_selector='all calendar seconds; exact rows in coverage_source_rows_2026.csv' if seconds else 'all rows for all_events; other columns use hist_ok_h1=true joined on event_id from wf_v30_oos2026/lags/K5/<month>.parquet AND start+5<=1796083199; id sets exactly match wf_v30_oos2026/prepared/cache/<month>.parquet',source_columns='clock,spot,perp,basis,eligible2' if seconds else ','.join(eventcols),formula='identical to original compute.py; UTC clock-1 calendar assignment; numpy linear pooled quantiles; labels denominator includes balanced; signed push formulas in README'))
for r in monthly:
 for k in ['calendar_seconds','both_vwap_seconds','share']:provenance.append(dict(output='monthly_coverage_2026.csv',row_key=r['month'],column=k,value=r[k],source=str(DER/'stage2_rms_full_v1/features'/f'{r["month"]}.parquet'),source_row_selector='all rows; complete UTC month',source_columns='clock,spot,perp',formula='count rows, count finite spot AND finite perp, both/calendar respectively'))
pd.DataFrame(monthly).to_csv(OUT/'monthly_coverage_2026.csv',index=False)
pd.DataFrame(trace).to_csv(OUT/'coverage_source_rows_2026.csv',index=False)
pd.DataFrame(provenance).to_csv(OUT/'source_cells_2026.csv',index=False)
pd.DataFrame(inputs).to_csv(OUT/'input_files_2026.csv',index=False)
# Write original historical rows byte-for-byte, replacing only the final 2026 row in v2.
lines=oldbytes.splitlines(keepends=True);header=next(csv.reader([lines[0].decode()]))
assert set(header)==set(d),(set(header)-set(d),set(d)-set(header))
buf=io.StringIO(newline='');writer=csv.DictWriter(buf,fieldnames=header,lineterminator='\n');writer.writerow(d)
with (OUT/'summary_by_period_v2.csv').open('xb') as f:f.write(b''.join(lines[:-1])+buf.getvalue().encode())
ck('historical_rows_preserved_bytewise',int((OUT/'summary_by_period_v2.csv').read_bytes().startswith(b''.join(lines[:-1]))),1)
for p,h in hashes.items():ck('original_output_sha256_unchanged',int(hashlib.sha256((OUT/p).read_bytes()).hexdigest()==h),1,p)
for r in inputs:
 st=Path(r['path']).stat();ck('source_bytes_unchanged',st.st_size,r['bytes'],r['path']);ck('source_mtime_unchanged',st.st_mtime_ns,r['mtime_ns'],r['path'],tol=0)
pd.DataFrame(checks).to_csv(OUT/'reconciliation_2026.csv',index=False)
assert all(x['pass_check'] for x in checks),pd.DataFrame(checks).loc[lambda x:~x.pass_check].to_string()
meta=dict(job_id=os.environ.get('SLURM_JOB_ID'),elapsed_seconds=time.time()-t0,checks=len(checks),failed_checks=0,months=MONTHS,original_output_hashes=hashes,raw_reconstruction=False,permissions_changed=False,read_scope='existing 2026 derivatives and published CSV tables')
(OUT/'run_metadata_2026.json').write_text(json.dumps(meta,indent=2))
print(json.dumps(d),flush=True);print(json.dumps(meta),flush=True)
