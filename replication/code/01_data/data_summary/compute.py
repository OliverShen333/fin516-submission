"""Read existing 2020--2025 derivatives and explicitly allowed published tables only."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
from pathlib import Path
import csv, json, os, time, hashlib
import numpy as np
import pandas as pd

BASE=Path(_fin_config.resolve('repo', ''))
OUT=BASE/'results/2026-12-06_data_summary'
DER=Path(_fin_config.resolve('data', 'derived'))
SIG=DER/'signal_dataset_v1'
MONTHS=[f'{y}-{m:02}' for y in range(2020,2026) for m in range(1,13)]
PERIODS={'2020':('2020-01-01','2021-01-01'),'P1':('2021-01-01','2022-07-08'),
 'P2':('2022-07-08','2023-03-22'),'P3':('2023-03-22','2026-01-01'),
 'P3a':('2023-03-22','2024-01-01'),'P3b':('2024-01-01','2025-01-01'),
 'P3c':('2025-01-01','2026-01-01'),'2021-2025':('2021-01-01','2026-01-01')}
OLD={'P1':'P0','P2':'P1','P3':'P2','P3a':'P2a','P3b':'P2b','P3c':'P2c'}
TS=lambda s:int(pd.Timestamp(s,tz='UTC').timestamp())
BOUNDS={p:(TS(a),TS(b)) for p,(a,b) in PERIODS.items()}
ATOM=['2020','P1','P2','P3a','P3b','P3c']
inputs=[]; checks=[]; monthly=[]; basis={p:[] for p in ATOM}; seconds={p:dict(calendar_seconds=0,both_vwap_seconds=0,spot_only_seconds=0,perp_only_seconds=0,neither_vwap_seconds=0,eligible_seconds=0) for p in ATOM}
raw=[]; events=[]; trace=[]

def read(path,cols=None):
 path=Path(path)
 if path.is_relative_to(DER):
  assert path.name[:7] in MONTHS, str(path)
  assert not any(x in path.parts for x in ['lockbox_2026','ext2026','raw']),str(path)
 frame=pd.read_parquet(path,columns=cols) if path.suffix=='.parquet' else pd.read_csv(path)
 inputs.append(dict(path=str(path),columns='|'.join(frame.columns),rows=len(frame),bytes=path.stat().st_size,mtime_ns=path.stat().st_mtime_ns))
 return frame

def check(name,value,expected,tol=1e-9,scope=''):
 diff=float(value)-float(expected)
 checks.append(dict(check=name,scope=scope,computed=value,published=expected,difference=diff,pass_check=abs(diff)<=tol))

def q(x,ps):
 a=np.asarray(x,dtype=float); a=a[np.isfinite(a)]
 return np.quantile(a,ps,method='linear') if len(a) else np.full(len(ps),np.nan)

t0=time.time()
eventcols=['event_id','month','day','start','driver','D','sigma0','formation_seconds','spot_push_bps','perp_push_bps','initial_deviation_bps']
for mo in MONTHS:
 print('READ',mo,flush=True)
 fp=DER/'stage2_rms_full_v1/features'/f'{mo}.parquet'
 f=read(fp,['clock','spot','perp','basis','eligible2'])
 lo=TS(mo+'-01'); hi=int((pd.Timestamp(mo+'-01',tz='UTC')+pd.offsets.MonthBegin()).timestamp())
 clock=f.clock.to_numpy(); assert len(clock)==hi-lo and clock[0]==lo+1 and clock[-1]==hi and np.all(np.diff(clock)==1)
 s=np.isfinite(f.spot.to_numpy()); p=np.isfinite(f.perp.to_numpy()); both=s&p
 check('finite_basis_equals_both_prices',np.sum(np.isfinite(f.basis)),np.sum(both),scope=mo)
 eligible=f.eligible2.to_numpy(bool); assert np.all(~eligible|both)
 monthly.append(dict(month=mo,calendar_seconds=len(f),both_vwap_seconds=int(both.sum()),share=float(both.mean())))
 for period in ATOM:
  a,b=BOUNDS[period]; mask=(clock-1>=a)&(clock-1<b)
  if not mask.any():continue
  values=dict(calendar_seconds=int(mask.sum()),both_vwap_seconds=int((mask&both).sum()),spot_only_seconds=int((mask&s&~p).sum()),perp_only_seconds=int((mask&p&~s).sum()),neither_vwap_seconds=int((mask&~s&~p).sum()),eligible_seconds=int((mask&eligible).sum()))
  for k,v in values.items():seconds[period][k]+=v
  basis[period].append(f.basis.to_numpy()[mask&both].copy())
  trace.append(dict(period=period,month=mo,source=str(fp),source_rows=f'clock-1 >= {a} and clock-1 < {b}; row_index_zero_based={np.flatnonzero(mask)[0]}..{np.flatnonzero(mask)[-1]}',**values))
 del f
 ep=SIG/('dev' if mo<'2025' else 'lockbox_2025')/f'{mo}.parquet'
 e=read(ep,eventcols); assert e.event_id.is_unique
 raw.append(e[['event_id','month','start']].copy())
 lag=read(SIG/'lags_v4/K5'/f'{mo}.parquet',['event_id','hist_ok_h1'])
 e=e.merge(lag,on='event_id',validate='one_to_one'); assert len(e)==len(raw[-1])
 ok=e.hist_ok_h1.to_numpy(bool)&(e.start.to_numpy()+5<=TS('2026-01-01')-1)
 if mo>='2021':
  ref=read(SIG/'wf_v9_K5S_roll/tasks'/f'{mo}_h5_main_preds.parquet',['event_id'])
  check('K5S_reconstructed_count_vs_published_predictions',ok.sum(),len(ref),scope=mo)
  ids=set(e.loc[ok,'event_id']); expected=set(ref.event_id)
  check('K5S_id_symmetric_difference',len(ids^expected),0,scope=mo)
  e=e.loc[e.event_id.isin(expected)].copy()
 else:e=e.loc[ok].copy()
 check('initial_deviation_equals_D_max_abs',np.max(np.abs(e.D-e.initial_deviation_bps)),0,tol=1e-8,scope=mo)
 events.append(e.drop(columns='hist_ok_h1'))

e=pd.concat(events,ignore_index=True); r=pd.concat(raw,ignore_index=True)
assert e.event_id.is_unique and r.event_id.is_unique
pd.DataFrame(monthly).to_csv(OUT/'monthly_coverage.csv',index=False)
pd.DataFrame(trace).to_csv(OUT/'coverage_source_rows.csv',index=False)
for p in ATOM:basis[p]=np.concatenate(basis[p])
GROUPS={p:[p] for p in ATOM};GROUPS['P3']=['P3a','P3b','P3c'];GROUPS['2021-2025']=['P1','P2','P3a','P3b','P3c']
rows=[]; provenance=[]
for period,(a,b) in BOUNDS.items():
 g=e[(e.start-1>=a)&(e.start-1<b)].copy(); n=len(g)
 d=dict(period=period,start_utc=PERIODS[period][0],end_utc_exclusive=PERIODS[period][1],old_period=OLD.get(period,''),sample='K5S h5 training events' if period=='2020' else 'K5S h5 published validation events')
 for k in seconds['2020']:d[k]=sum(seconds[p][k] for p in GROUPS[period])
 for field in ['both_vwap','spot_only','perp_only','neither_vwap']:d[field+'_share']=d[field+'_seconds']/d['calendar_seconds']
 d['all_events']=int(((r.start-1>=a)&(r.start-1<b)).sum()); d['k5s_h5_events']=n
 for driver in ['perp_dominant','spot_dominant','balanced']:
  d[driver+'_events']=int((g.driver==driver).sum());d[driver+'_share']=d[driver+'_events']/n
 assert sum(d[x+'_events'] for x in ['perp_dominant','spot_dominant','balanced'])==n
 for key,v in zip(['D_q50_bp','D_q90_bp','D_q99_bp'],q(g.D,[.5,.9,.99])):d[key]=v
 d['sigma0_q50_bp']=q(g.sigma0,[.5])[0]
 vals=basis[GROUPS[period][0]] if len(GROUPS[period])==1 else np.concatenate([basis[p] for p in GROUPS[period]])
 for key,v in zip(['basis_q10_bp','basis_q50_bp','basis_q90_bp'],q(vals,[.1,.5,.9])):d[key]=v
 d['formation_valid_events']=int(np.isfinite(g.formation_seconds).sum())
 d['formation_seconds_q50'],d['formation_seconds_q90']=q(g.formation_seconds,[.5,.9])
 d['formation_le1_share']=float((g.loc[np.isfinite(g.formation_seconds),'formation_seconds']<=1).mean())
 sp=g.spot_push_bps.to_numpy(); pp=g.perp_push_bps.to_numpy(); total=sp+pp
 valid=np.isfinite(sp)&np.isfinite(pp)&(total!=0)
 d['push_share_valid_events']=int(valid.sum())
 d['larger_signed_push_share_q50']=q(np.maximum(sp[valid],pp[valid])/total[valid],[.5])[0]
 positive=np.maximum(sp,0)+np.maximum(pp,0); posvalid=np.isfinite(positive)&(positive>0)
 d['larger_positive_push_share_q50']=q(np.maximum(sp[posvalid],pp[posvalid])/positive[posvalid],[.5])[0]
 valid=np.isfinite(total)&np.isfinite(g.initial_deviation_bps)&(g.initial_deviation_bps>0)
 ratio=total[valid]/g.initial_deviation_bps.to_numpy()[valid]
 d['push_D_valid_events']=int(valid.sum());d['sum_signed_push_over_D_q50']=q(ratio,[.5])[0]
 d['sum_signed_push_over_D_in_08_12_share']=float(((ratio>=.8)&(ratio<=1.2)).mean())
 d['nonpositive_push_sum_events']=int((np.isfinite(total)&(total<=0)).sum())
 d['D_sigma_formation_denominator']=n
 rows.append(d)
 for col,value in d.items():
  if col in ['period','start_utc','end_utc_exclusive','old_period','sample']:continue
  if col.startswith('basis_') or col in seconds['2020'] or col in ['both_vwap_share','spot_only_share','perp_only_share','neither_vwap_share']:
   source=_fin_config.resolve('data', 'derived/stage2_rms_full_v1/features/<YYYY-MM>.parquet'); selection=f'2020-01..2025-12 explicit month whitelist; clock-1 in [{a},{b}); precise contributing source rows in coverage_source_rows.csv'
   columns='clock,spot,perp,basis,eligible2'; formula='basis quantiles: finite spot AND finite perp; stored basis=10000*(log(perp)-log(spot)); eligible=eligible2; availability fractions denominator=calendar_seconds'
  else:
   source=_fin_config.resolve('data', 'derived/signal_dataset_v1/{dev for 2020-2024,lockbox_2025 for 2025}/<YYYY-MM>.parquet')
   selection=f'start-1 in [{a},{b}), matching stored day; all_events uses all rows; other event fields use published wf_v9_K5S_roll/tasks/<YYYY-MM>_h5_main_preds.parquet event_id membership for 2021-2025; 2020 uses lags_v4/K5/<YYYY-MM>.parquet hist_ok_h1 and global h5 calendar bound'
   columns=','.join(eventcols);formula='event-weighted; numpy linear quantiles; labels denominator includes balanced; push formulas in README.md'
  provenance.append(dict(output='summary_by_period.csv',row_key=period,column=col,value=value,source=source,source_row_selector=selection,source_columns=columns,formula=formula))

summary=pd.DataFrame(rows)
published=read(BASE/'results/2026-12-02_regime_variation/tables/period_sample_counts.csv')
for p,old in OLD.items():
 check('Table1_h5_events',summary.set_index('period').loc[p,'k5s_h5_events'],published[(published.horizon==5)&(published.period==old)].n.iloc[0],scope=p+' <- '+old)
check('Table1_h5_total',summary.set_index('period').loc['2021-2025','k5s_h5_events'],1587304,scope='2021-2025')
annual=read(BASE/'results/2026-12-05_delay23/tables/D_quantiles.csv')
for _,row in annual.iterrows():
 g=e[e.month>='2021'] if row.year=='all' else e[e.month.str[:4]==str(row.year)]
 check('p47_D_n',len(g),row.n,scope=str(row.year))
 for frac,col in [(.5,'D_q50'),(.9,'D_q90'),(.99,'D_q99')]:check('p47_'+col,q(g.D,[frac])[0],row[col],scope=str(row.year))
ledger=read(BASE/'paper/ledger/ledger.csv')
for id,col in [('data.calendar_seconds','calendar_seconds'),('data.both_vwap_seconds','both_vwap_seconds'),('data.eligible_seconds','eligible_seconds'),('data.events_k5s_eligible','k5s_h5_events')]:
 actual=summary[summary.period.isin(ATOM)][col].sum(); lr=ledger[ledger.id==id].iloc[0]
 check('ledger_'+id,actual,float(lr.value),scope='2020-2025')
for id,col in [('data.events_total','all_events'),('data.events_open_F03','all_events')]:
 if (ledger.id==id).any():check('ledger_'+id,summary[summary.period.isin(ATOM)][col].sum(),float(ledger[ledger.id==id].value.iloc[0]),scope='2020-2025')
# p48 uses one fewer event at common h60 boundary; preserve this sample difference explicitly.
p48=read(BASE/'results/2026-12-05_supp23_horizon_composition/tables/sample_counts.csv').iloc[0]
check('p48_original_events',len(e[e.month>='2021']),p48.original_events,scope='2021-2025')
check('p48_balanced_original',int(((e.month>='2021')&(e.driver=='balanced')).sum()),p48.balanced_original,scope='2021-2025')
check('p48_common_events_plus_h60_excluded',len(e[e.month>='2021']),p48.common_events+p48.h60_boundary_excluded,scope='2021-2025')

# 2026: sole data input is this published CSV; never read 2026 parquet or manifests.
comp_path=BASE/'results/2026-12-06_oos2026_desc/tables/oos2026/composition.csv'
comp=read(comp_path); g=comp[comp['sample']=='overall']; assert len(g)==3
oos=dict(period='2026-published-Jan-Nov',start_utc='2026-01-01',end_utc_exclusive='2026-12-01',sample='published 2026 signal event sample; Jan-Nov only',k5s_h5_events=int(g.denominator.iloc[0]))
prep_path=BASE/'results/2026-12-06_oos2026_run/tables/preparation_structure.csv'
prep=read(prep_path); prep=prep[prep.month.astype(str).str.startswith('2026-')]
assert len(prep)==11
oos['all_events']=int(prep.raw_rows.sum())
check('published_2026_prepared_vs_composition',prep.prepared_rows.sum(),oos['k5s_h5_events'],scope='2026 Jan-Nov')
for _,row in g.iterrows():
 oos[row.driver+'_events']=int(row.n);oos[row.driver+'_share']=row['share']
check('published_2026_label_count_sum',g.n.sum(),g.denominator.iloc[0],scope='2026 Jan-Nov')
summary=pd.concat([summary,pd.DataFrame([oos])],ignore_index=True)
summary.to_csv(OUT/'summary_by_period.csv',index=False)
for col,value in oos.items():
 if col in ['period','start_utc','end_utc_exclusive','sample']:continue
 provenance.append(dict(output='summary_by_period.csv',row_key=oos['period'],column=col,value=value,source=str(prep_path if col=='all_events' else comp_path),source_row_selector='month starts 2026-' if col=='all_events' else 'sample=overall; driver='+col.removesuffix('_events').removesuffix('_share'),source_columns='raw_rows' if col=='all_events' else 'n,denominator,share',formula='sum raw_rows across 11 published monthly records' if col=='all_events' else 'direct published count/share; k5s_h5_events uses denominator, matches published preparation_structure prepared_rows; 2026 unavailable fields blank'))
for row in monthly:
 for col in ['calendar_seconds','both_vwap_seconds','share']:
  provenance.append(dict(output='monthly_coverage.csv',row_key=row['month'],column=col,value=row[col],source=str(DER/'stage2_rms_full_v1/features'/f'{row["month"]}.parquet'),source_row_selector='all rows; exact UTC calendar month',source_columns='clock,spot,perp',formula='calendar_seconds=row count; both_vwap_seconds=count finite spot AND finite perp; share=both/calendar'))
pd.DataFrame(provenance).to_csv(OUT/'source_cells.csv',index=False)
pd.DataFrame(checks).to_csv(OUT/'reconciliation.csv',index=False)
pd.DataFrame(inputs).to_csv(OUT/'input_files.csv',index=False)
schema={'quantile_method':'numpy linear','utc_end_exclusive':True,'months':MONTHS,'job_id':os.environ.get('SLURM_JOB_ID'),'elapsed_seconds':time.time()-t0,'checks':len(checks),'failed_checks':sum(not v['pass_check'] for v in checks),'event_rows_all':len(r),'event_rows_k5s_h5':len(e),'published_2026_D_quantiles':'absent from inspected published CSV table schemas; blank','2026_raw_reads':0}
(OUT/'run_metadata.json').write_text(json.dumps(schema,indent=2))
print(json.dumps(schema),flush=True)
