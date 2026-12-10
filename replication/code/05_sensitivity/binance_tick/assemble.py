"""Assemble the 14 market-years and documented source checks on Slurm."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
from pathlib import Path
import hashlib, json, os
import numpy as np
import pandas as pd
from compute import hist_quantile, ROOT, OUT, BASE

assert 'SLURM_JOB_ID' in os.environ
keys=[(m,y) for m in ['spot','perp'] for y in range(2020,2027)]
frames=[];daily=[];recon=[];metadata=[]
for m,y in keys:
    stem=f'{m}_{y}'
    frames.append(pd.read_csv(OUT/'parts'/f'{stem}.csv'))
    daily.append(pd.read_csv(OUT/'parts'/f'{stem}_daily.csv'))
    recon.append(pd.read_csv(OUT/'parts'/f'{stem}_reconciliation.csv'))
    metadata.append(json.loads((OUT/'parts'/f'{stem}_metadata.json').read_text()))
d=pd.concat(frames,ignore_index=True);dd=pd.concat(daily,ignore_index=True);rc=pd.concat(recon,ignore_index=True)
assert len(d)==14 and len(dd)==len(rc)==98
assert d[['market','year']].drop_duplicates().shape[0]==14
assert (d.sample_days==7).all() and rc.pass_check.all()
assert np.allclose(d.zero_change_share+d.one_tick_share+d.greater_than_one_tick_share+d.positive_below_tick_share,1,atol=1e-14)
assert (d.adjacent_trade_pairs==d.agg_trade_records-7).all()
assert np.allclose(d.tick_bp,d.tick_USDT/d.median_trade_price_USDT*10000,rtol=1e-14)
for r in d.itertuples():
    sel=dd[(dd.market==r.market)&(dd.year==r.year)]
    assert sel.agg_records.sum()==r.agg_trade_records
    assert sel.adjacent_pairs.sum()==r.adjacent_trade_pairs
    assert sel.vwap_adjacent_pairs.sum()==r.vwap_adjacent_pairs
    assert sel.tick_USDT.mode().size==1 and sel.tick_USDT.mode().iloc[0]==r.tick_USDT

# Independent multiset quantile check, including even-n interpolation and zeros.
from collections import Counter
for arr in [[1,1,2,9],[0,0,0,1,2,11],[2],[3,3,4,5,7,8,8]]:
    assert np.allclose(hist_quantile(Counter(arr),[.1,.5,.9,.99]),np.quantile(arr,[.1,.5,.9,.99],method='linear'),rtol=0,atol=1e-12)

ledger_path=BASE/'paper/ledger/ledger.csv'
ledger=pd.read_csv(ledger_path,low_memory=False)
# Use column names from the existing ledger, retaining the entire matching rows.
rows=ledger[ledger.iloc[:,0].isin(['p47.D.all.D_q50','p47.D.all.D_q10'])]
assert len(rows)==2
d50=float(rows.loc[rows.iloc[:,0]=='p47.D.all.D_q50'].iloc[0,3])
d10=float(rows.loc[rows.iloc[:,0]=='p47.D.all.D_q10'].iloc[0,3])
pub_path=BASE/'results/2026-12-05_delay23/tables/D_quantiles.csv'
pub=pd.read_csv(pub_path);pub=pub[pub.year=='all'].iloc[0]
assert d50==pub.D_q50 and d10==pub.D_q10
summary_path=BASE/'results/2026-12-06_data_summary/summary_by_period.csv'
data_summary=pd.read_csv(summary_path).set_index('period').loc['2021-2025']
assert d50==data_summary.D_q50_bp and int(pub.n)==int(data_summary.k5s_h5_events)
summary=d[['market','year','sample_start_utc','sample_end_utc_exclusive','tick_USDT','median_trade_price_USDT','tick_bp']].copy()
summary['D_q50_bp']=d50;summary['D_q10_bp']=d10
summary['tick_bp_over_D_q50']=summary.tick_bp/d50
summary['tick_bp_over_D_q10']=summary.tick_bp/d10

monthly_path=BASE/'results/2026-12-06_data_summary/monthly_dataset.csv'
monthly=pd.read_csv(monthly_path)
mc=[]
for m,y in keys:
    mo=f'{y}-01';path=ROOT/'derived/all_months_v1/prices'/mo/f'{m}.parquet'
    cache=pd.read_parquet(path,columns=['agg_count'])
    ref=monthly[(monthly.month==mo)&(monthly.market==m)].iloc[0]
    total=int(cache.agg_count.sum())
    assert total==int(ref.aggregate_trade_records_total)
    week=int(d[(d.market==m)&(d.year==y)].agg_trade_records.iloc[0])
    assert 0<week<=total
    mc.append(dict(market=m,year=y,week_raw_records=week,month_cache_records=total,
                   month_published_records=int(ref.aggregate_trade_records_total),
                   month_archive_records=int(ref.archive_records_total),difference=total-int(ref.aggregate_trade_records_total),pass_check=True,
                   source=str(monthly_path),cache_source=str(path)))

pilot=pd.read_csv(OUT/'parts/spot_2020_pilot.csv').iloc[0]
first=dd[(dd.market=='spot')&(dd.year==2020)].iloc[0]
assert pilot.agg_trade_records==first.agg_records and pilot.tick_USDT==first.tick_USDT
assert all(x['source_stat_unchanged'] and x['checks_passed'] for x in metadata)
for p in metadata:
    stat=Path(p['source']).stat()
    assert (stat.st_size,stat.st_mtime_ns)==(p['source_bytes'],p['source_mtime_ns'])

d.to_csv(OUT/'tables/tick_by_market_year.csv',index=False)
summary.to_csv(OUT/'tables/tick_summary.csv',index=False)
dd.to_csv(OUT/'tables/tick_daily.csv',index=False)
rc.to_csv(OUT/'tables/reconciliation_daily.csv',index=False)
pd.DataFrame(mc).to_csv(OUT/'tables/reconciliation_monthly.csv',index=False)
pd.DataFrame(metadata).to_csv(OUT/'tables/input_files.csv',index=False)
rows.to_csv(OUT/'tables/D_reference_ledger_rows.csv',index=False)

mn=float(d.tick_bp.min());mx=float(d.tick_bp.max());ratio=float(summary.tick_bp_over_D_q10.max())
assert mx<d10<d50
lead=f"Empirical trade-price ticks across 14 market-years range from {mn:.6f} to {mx:.6f} bp; maximum tick/D10 is {ratio:.2%}. Trade-price discreteness does not identify quoted spreads or bid-ask bounce."
jobs=sorted(set(x['job_id'] for x in metadata))
array_jobs=os.environ.get('TICK_ARRAY_JOB_IDS','see job logs').split(':')
subverify_path=OUT/'submode_verification.json'
subverify=json.loads(subverify_path.read_text()) if subverify_path.exists() else None
if subverify:
    raw_pairs=pd.read_csv(OUT/'tables/submode_tick_raw_pairs.csv')
    assert len(raw_pairs)==subverify['pairs'] and raw_pairs.decimal_verification_pass.all()
pilotmeta=json.loads((OUT/'parts/spot_2020_pilot_metadata.json').read_text())
(OUT/'README.md').write_text(lead+'\nSee tick_summary.csv, tick_daily.csv and reconciliation tables for source cells and checks.\n')
(OUT/'run_metadata.json').write_text(json.dumps(dict(assembly_job=os.environ['SLURM_JOB_ID'],pilot_job=pilotmeta['job_id'],
    compute_jobs=jobs,compute_array_parent_jobs=array_jobs,market_years=14,market_days=98,daily_checks_passed=98,monthly_checks_passed=14,
    D_q50_bp=d50,D_q10_bp=d10,tick_bp_min=mn,tick_bp_max=mx,maximum_tick_over_D_q10=ratio,
    submode_decimal_verification=subverify,
    assembly_code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),indent=2))
print(lead,flush=True)
print(summary.to_string(index=False),flush=True)
