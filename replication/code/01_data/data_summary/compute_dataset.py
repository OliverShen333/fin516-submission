"""Dataset-only summaries from existing audited second caches, 2020--2026 Nov."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
_fin_sys.path.insert(0, str(_fin_package / "code/01_data"))
from stage_io import frame as _atomic_frame, text as _atomic_text
from pathlib import Path
import csv,gc,hashlib,json,os,time
import numpy as np
import pandas as pd
OUT=_fin_config.RESULTS_DIR/'2026-12-06_data_summary';BASE=_fin_config.REPO_DIR
OUT.mkdir(parents=True,exist_ok=True)
DER=Path(_fin_config.resolve('data', 'derived'))
MONTHS=[f'{y}-{m:02}' for y in range(2020,2027) for m in range(1,13) if (y,m)<=(2026,11)]
PERIODS={'2020':('2020-01-01','2021-01-01'),'P1':('2021-01-01','2022-07-08'),'P2':('2022-07-08','2023-03-22'),'P3':('2023-03-22','2026-01-01'),'P3a':('2023-03-22','2024-01-01'),'P3b':('2024-01-01','2025-01-01'),'P3c':('2025-01-01','2026-01-01'),'2021-2025':('2021-01-01','2026-01-01'),'2026-Jan-Nov':('2026-01-01','2026-12-01')}
TS=lambda x:int(pd.Timestamp(x,tz='UTC').timestamp())
BOUNDS={p:(TS(a),TS(b)) for p,(a,b) in PERIODS.items()}
ATOM=['2020','P1','P2','P3a','P3b','P3c','2026-Jan-Nov']
GROUPS={p:[p] for p in ATOM};GROUPS['P3']=['P3a','P3b','P3c'];GROUPS['2021-2025']=['P1','P2','P3a','P3b','P3c']
arrays={p:{k:[] for k in ['spot_price','perp_price','spot_return','perp_return','basis']} for p in ATOM}
fields=['calendar_seconds','both_vwap_seconds','spot_active_seconds','perp_active_seconds','spot_aggregate_trade_records_total','perp_aggregate_trade_records_total','spot_archive_records_total','perp_archive_records_total','spot_quantity_BTC_total','perp_quantity_BTC_total','spot_turnover_USDT_total','perp_turnover_USDT_total']
sums={p:{k:0 for k in fields} for p in ATOM}
checks=[];inputs=[];parts=[];monthly=[];differences=[];last=None;t0=time.time()
oldfiles=['summary_by_period.csv','summary_by_period_v2.csv','monthly_coverage.csv','monthly_coverage_2026.csv','source_cells.csv','source_cells_2026.csv']
hashes={f:hashlib.sha256((OUT/f).read_bytes()).hexdigest() for f in oldfiles}
reference=pd.read_csv(OUT/'summary_by_period_v2.csv').set_index('period')
monthref=pd.concat([pd.read_csv(OUT/'monthly_coverage.csv'),pd.read_csv(OUT/'monthly_coverage_2026.csv')]).set_index('month')
def read(path,columns=None):
 stat=path.stat()
 if path.suffix=='.parquet':d=pd.read_parquet(path,columns=columns)
 elif path.suffix=='.csv':d=pd.read_csv(path)
 else:d=json.loads(path.read_text())
 inputs.append(dict(path=str(path),source_columns='|'.join(columns) if columns else 'all',rows=len(d),bytes=stat.st_size,mtime_ns=stat.st_mtime_ns))
 return d
def ck(name,a,b,scope='',tol=1e-8,expected_difference=False):
 delta=float(a)-float(b);checks.append(dict(check=name,scope=scope,computed=a,reference=b,difference=delta,pass_check=bool(abs(delta)<=tol),expected_difference=expected_difference))
for mo in MONTHS:
 print('READ',mo,flush=True)
 folder=DER/'all_months_v1/prices'/mo
 data={m:read(folder/f'{m}.parquet',['grid_us','vwap1','quantity','agg_count']) for m in ['spot','perp']}
 f=read(DER/'stage2_rms_full_v1/features'/f'{mo}.parquet',['clock','spot','perp','basis'])
 cl=f.clock.to_numpy();grid=data['spot'].grid_us.to_numpy(); n=len(f)
 left=pd.Timestamp(mo+'-01',tz='UTC');right=left+pd.offsets.MonthBegin();lo=int(left.timestamp());hi=int(right.timestamp())
 assert n==hi-lo and cl[0]==lo+1 and cl[-1]==hi and np.all(np.diff(cl)==1)
 assert np.array_equal(grid,data['perp'].grid_us) and np.array_equal(grid,cl*1000000-1)
 prices={m:data[m].vwap1.to_numpy() for m in data};both=np.isfinite(prices['spot'])&np.isfinite(prices['perp'])
 ck('monthly_both_vs_previous_summary',int(both.sum()),int(monthref.loc[mo,'both_vwap_seconds']),mo)
 ck('monthly_calendar_vs_previous_summary',n,int(monthref.loc[mo,'calendar_seconds']),mo)
 basis=10000*np.log(prices['perp']/prices['spot'])
 ck('basis_vs_existing_features_max_abs',float(np.max(abs(basis[both]-f.basis.to_numpy()[both]))),0,mo)
 rets={}
 for m in data:
  ck('price_equals_existing_features',float(np.max(abs(prices[m][both]-f[m].to_numpy()[both]))),0,mo+':'+m)
  active=data[m].agg_count.to_numpy()>0; assert np.array_equal(active,np.isfinite(prices[m]))
  assert np.array_equal(active,data[m].quantity.to_numpy()>0)
  prev=np.r_[last[m] if last else np.nan,prices[m][:-1]]
  prevboth=np.r_[last['both'] if last else False,both[:-1]]
  valid=both&prevboth
  rr=np.full(n,np.nan);rr[valid]=10000*(np.log(prices[m][valid])-np.log(prev[valid]));rets[m]=rr
 manifest=read(folder/'manifest.json')
 while 'scans' not in manifest:
  source=Path(manifest['source_manifest']);assert source.is_relative_to(DER)
  manifest=read(source)
 archive={row['market']:int(row['records']) for row in manifest['scans']}
 daily={}
 for m in data:
  if mo<'2026':
   path=DER/'full_trade_audit_v1'/f'{m}_{mo}_daily.csv';audit=read(path);audit['ts']=pd.to_datetime(audit.date,utc=True).astype('int64')//10**9;daily[m]=audit
   ck('archive_daily_vs_cache_manifest_records',int(audit.agg_records.sum()),archive[m],mo+':'+m)
  clean=int(data[m].agg_count.sum());qty=float(data[m].quantity.sum())
  if clean!=archive[m]:differences.append(dict(month=mo,market=m,archive_records=archive[m],clean_records=clean,excluded_records=archive[m]-clean,reason='Existing cache exact duplicate/replay exclusion; inspect its manifest and source builder'))
  monthly.append(dict(month=mo,market=m,calendar_seconds=n,days=n/86400,aggregate_trade_records_total=clean,archive_records_total=archive[m],quantity_BTC_total=qty,turnover_USDT_total=float(np.nansum(prices[m]*data[m].quantity.to_numpy())),active_seconds=int((data[m].agg_count>0).sum()),both_vwap_seconds=int(both.sum()),return_observations=int(np.isfinite(rets[m]).sum())))
 for period in ATOM:
  a,b=BOUNDS[period];mask=(cl-1>=a)&(cl-1<b)
  if not mask.any():continue
  vals=dict(calendar_seconds=int(mask.sum()),both_vwap_seconds=int((mask&both).sum()))
  for m in data:
   v=data[m];vals[m+'_active_seconds']=int((mask&(v.agg_count.to_numpy()>0)).sum());vals[m+'_aggregate_trade_records_total']=int(v.agg_count.to_numpy()[mask].sum())
   vals[m+'_quantity_BTC_total']=float(v.quantity.to_numpy()[mask].sum());vals[m+'_turnover_USDT_total']=float(np.nansum(prices[m][mask]*v.quantity.to_numpy()[mask]))
   if mo<'2026':vals[m+'_archive_records_total']=int(daily[m].loc[(daily[m].ts>=a)&(daily[m].ts<b),'agg_records'].sum())
   else:vals[m+'_archive_records_total']=archive[m]
   arrays[period][m+'_price'].append(prices[m][mask&both].copy());arrays[period][m+'_return'].append(rets[m][mask&np.isfinite(rets[m])].copy())
  arrays[period]['basis'].append(basis[mask&both].copy())
  for k,v in vals.items():sums[period][k]+=v
  parts.append(dict(period=period,month=mo,source_rows=f'row_index_zero_based={np.flatnonzero(mask)[0]}..{np.flatnonzero(mask)[-1]}; clock-1 in [{a},{b})',**vals))
 last={m:float(prices[m][-1]) for m in data};last['both']=bool(both[-1])
 del data,f,prices,basis,rets,prev,rr;gc.collect()
for p in ATOM:
 for k in arrays[p]:arrays[p][k]=np.concatenate(arrays[p][k])
rows=[];long=[];provenance=[]
for period in PERIODS:
 print('SUMMARIZE',period,flush=True)
 d=dict(period=period,start_utc=PERIODS[period][0],end_utc_exclusive=PERIODS[period][1])
 for k in fields:d[k]=sum(sums[p][k] for p in GROUPS[period])
 d['days']=d['calendar_seconds']/86400;d['both_vwap_share']=d['both_vwap_seconds']/d['calendar_seconds']
 for m in ['spot','perp']:
  arr=arrays[GROUPS[period][0]][m+'_price'] if len(GROUPS[period])==1 else np.concatenate([arrays[p][m+'_price'] for p in GROUPS[period]])
  for k,v in zip(['price_USDT_q10','price_USDT_q50','price_USDT_q90'],np.quantile(arr,[.1,.5,.9],method='linear')):d[m+'_'+k]=v
  del arr
  r=arrays[GROUPS[period][0]][m+'_return'] if len(GROUPS[period])==1 else np.concatenate([arrays[p][m+'_return'] for p in GROUPS[period]])
  d[m+'_return_observations']=len(r);d[m+'_return_sd_bp']=float(np.std(r,ddof=1));med=np.median(r);d[m+'_return_mad_scaled_bp']=float(1.4826*np.median(abs(r-med)));del r
  d[m+'_aggregate_trade_records_per_day']=d[m+'_aggregate_trade_records_total']/d['days']
  d[m+'_archive_records_per_day']=d[m+'_archive_records_total']/d['days']
  d[m+'_quantity_BTC_per_day']=d[m+'_quantity_BTC_total']/d['days']
  d[m+'_turnover_USDT_million_per_day']=d[m+'_turnover_USDT_total']/d['days']/1e6
  d[m+'_mean_aggregate_records_per_second']=d[m+'_aggregate_trade_records_total']/d['calendar_seconds']
  d[m+'_active_seconds_share']=d[m+'_active_seconds']/d['calendar_seconds']
  expected_active=int(reference.loc[period,'both_vwap_seconds']+reference.loc[period,'spot_only_seconds' if m=='spot' else 'perp_only_seconds'])
  ck('active_seconds_vs_previous_coverage',d[m+'_active_seconds'],expected_active,period+':'+m)
  for k in ['aggregate_trade_records_total','aggregate_trade_records_per_day','archive_records_total','archive_records_per_day','quantity_BTC_total','quantity_BTC_per_day','turnover_USDT_total','turnover_USDT_million_per_day','price_USDT_q10','price_USDT_q50','price_USDT_q90','return_observations','return_sd_bp','return_mad_scaled_bp','mean_aggregate_records_per_second','active_seconds','active_seconds_share']:
   long.append(dict(period=period,metric=k,market=m,value=d[m+'_'+k]))
 bb=arrays[GROUPS[period][0]]['basis'] if len(GROUPS[period])==1 else np.concatenate([arrays[p]['basis'] for p in GROUPS[period]])
 for k,v in zip(['basis_q10_bp','basis_q50_bp','basis_q90_bp'],np.quantile(bb,[.1,.5,.9],method='linear')):d[k]=v;ck('basis_quantile_vs_previous_summary',v,float(reference.loc[period,k]),period+':'+k)
 del bb
 for k in ['calendar_seconds','both_vwap_seconds','both_vwap_share']:ck('coverage_vs_previous_summary',d[k],float(reference.loc[period,k]),period+':'+k)
 rows.append(d)
 for k,v in d.items():
  if k in ['period','start_utc','end_utc_exclusive']:continue
  provenance.append(dict(output='summary_by_period_dataset.csv',row_key=period,column=k,value=v,source=str(DER/'all_months_v1/prices/<month>/{spot,perp}.parquet') if 'archive_records' not in k else str(DER/'full_trade_audit_v1/<market>_<month>_daily.csv')+' for 2020-2025; '+str(DER/'all_months_v1/prices/<2026-month>/manifest.json')+' scans.records for 2026',source_row_selector='explicit months 2020-01..2026-11; period bounds on floor(grid_us/1e6); exact contributing row ranges in period_parts_dataset.csv; return assigned to later endpoint, both prices finite at both consecutive seconds',source_columns='grid_us,vwap1,quantity,agg_count; paired market vwap1; daily date,agg_records; manifest scans.market,records',formula='definitions in README_dataset.md and compute_dataset.py; daily averages divide complete calendar days, volumes include every own-market trade second; price/return stats use paired seconds only'))
frame=pd.DataFrame(rows);_atomic_frame(frame,'to_csv',OUT/'summary_by_period_dataset.csv', index=False)
wide=pd.DataFrame(long).pivot(index=['period','metric'],columns='market',values='value').reset_index()[['period','metric','spot','perp']];_atomic_frame(wide,'to_csv',OUT/'market_comparison_dataset.csv', index=False)
_atomic_frame(pd.DataFrame(monthly),'to_csv',OUT/'monthly_dataset.csv', index=False);_atomic_frame(pd.DataFrame(parts),'to_csv',OUT/'period_parts_dataset.csv', index=False)
_atomic_frame(pd.DataFrame(differences,columns=['month','market','archive_records','clean_records','excluded_records','reason']),'to_csv',OUT/'record_differences_dataset.csv', index=False)
_atomic_frame(pd.DataFrame(provenance),'to_csv',OUT/'source_cells_dataset.csv', index=False)
for p,h in hashes.items():ck('previous_output_sha256_preserved',int(hashlib.sha256((OUT/p).read_bytes()).hexdigest()==h),1,p)
for v in inputs:
 st=Path(v['path']).stat();ck('source_bytes_preserved',st.st_size,v['bytes'],v['path']);ck('source_mtime_preserved',int(st.st_mtime_ns),int(v['mtime_ns']),v['path'],tol=0)
_atomic_frame(pd.DataFrame(inputs),'to_csv',OUT/'input_files_dataset.csv', index=False);_atomic_frame(pd.DataFrame(checks),'to_csv',OUT/'reconciliation_dataset.csv', index=False)
assert all(v['pass_check'] for v in checks),pd.DataFrame(checks).loc[lambda x:~x.pass_check].to_string()
meta=dict(job_id=os.environ.get('SLURM_JOB_ID'),checks=len(checks),failed_checks=0,elapsed_seconds=time.time()-t0,raw_archives_read=False,previous_output_hashes=hashes,record_differences=differences,return_definition='10000*(log(VWAP_t)-log(VWAP_t-1)), both markets finite at both consecutive seconds; later endpoint calendar assignment; ddof=1; 1.4826*median(abs(r-median(r)))',months=MONTHS)
_atomic_text(OUT/'run_metadata_dataset.json',json.dumps(meta,indent=2));print(json.dumps(meta),flush=True)
