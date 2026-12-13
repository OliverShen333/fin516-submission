"""Read-only Binance January trade-price audit; run only through Slurm.

Task conventions approved by coordinator msg_daeb89b3679c: UTC days,
aggregate rows, common market-year median denominator, exclude midnight pairs.
"""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
from pathlib import Path
from collections import Counter
import argparse, hashlib, json, os, time, zipfile
import numpy as np
import pandas as pd

BASE = _fin_config.REPO_DIR
OUT = BASE / 'results/2026-12-06_binance_tick'
ROOT = Path(_fin_config.resolve('data', ''))

def hist_add(hist, values):
    vals, counts = np.unique(values, return_counts=True)
    hist.update(dict(zip(map(int, vals), map(int, counts))))

def hist_quantile(hist, probs):
    """Exact NumPy method='linear' quantile of an integer-valued multiset."""
    vals = np.array(sorted(hist), dtype=np.int64)
    counts = np.array([hist[int(v)] for v in vals], dtype=np.int64)
    cum = np.cumsum(counts)
    loc = (int(cum[-1]) - 1) * np.asarray(probs)
    lo, hi = np.floor(loc).astype(np.int64), np.ceil(loc).astype(np.int64)
    v0, v1 = vals[np.searchsorted(cum, lo, side='right')], vals[np.searchsorted(cum, hi, side='right')]
    return v0 + (loc - lo) * (v1 - v0)

def run(task, days, pilot):
    tic = time.time()
    market, year = ('spot' if task < 7 else 'perp'), 2020 + task % 7
    month = f'{year}-01'
    manifest = ROOT / ('manifests/through_2026-11.json' if year == 2026 else 'manifests/all.json')
    row = next(r for r in json.loads(manifest.read_text()) if r['dataset'] == f'binance_{market}_aggTrades' and r['date'] == month)
    path = _fin_config.RAW_DIR / row['path']
    before = path.stat()
    assert before.st_size == row['size'], 'archive size mismatch'
    lo = int(pd.Timestamp(month + '-01', tz='UTC').timestamp())
    hi = lo + days * 86400
    price_hist, diff_hist = Counter(), Counter()
    daily = [dict(date=f'{month}-{i+1:02}', records=0, pairs=0, tick_cents=None, example=None,
                  price_hist=Counter(), diff_hist=Counter(),
                  qty=np.zeros(86400), notional=np.zeros(86400), sec_count=np.zeros(86400, dtype=np.int64)) for i in range(days)]
    prev_t = prev_id = prev_p = prev_day = None
    scanned = 0
    units = set()
    reached_end = False
    first_rows = []
    backward = bad_id = 0
    with zipfile.ZipFile(path) as z:
        members = [x for x in z.namelist() if not x.endswith('/')]
        canonical = f'BTCUSDT-aggTrades-{month}.csv'
        assert canonical in members or len(members) == 1
        member = canonical if canonical in members else members[0]
        with z.open(member) as f:
            header = not f.readline().decode().split(',')[0].isdigit()
        with z.open(member) as f:
            for chunk in pd.read_csv(f, header=None, skiprows=int(header), usecols=[0,1,2,5],
                                     names=['id','price','quantity','timestamp'], chunksize=500000):
                ids = chunk.id.to_numpy(np.int64)
                raw = chunk.timestamp.to_numpy(np.int64)
                unit = 'us' if raw[0] > 10**14 else 'ms'
                units.add(unit)
                t = raw * (1 if unit == 'us' else 1000)
                dt = np.diff(np.r_[prev_t,t] if prev_t is not None else t)
                di = np.diff(np.r_[prev_id,ids] if prev_id is not None else ids)
                backward += int((dt < 0).sum())
                bad_id += int((di <= 0).sum())
                assert backward == 0 and bad_id == 0, 'Uncertain chronology: ask coordinator'
                prev_t, prev_id = int(t[-1]), int(ids[-1])
                scanned += len(chunk)
                keep = (t >= lo*10**6) & (t < hi*10**6)
                t = t[keep]
                p = chunk.price.to_numpy(float)[keep]
                q = chunk.quantity.to_numpy(float)[keep]
                assert np.isfinite(p).all() and np.isfinite(q).all() and (p>0).all() and (q>0).all()
                cents = np.rint(p * 100).astype(np.int64)
                assert np.max(abs(p - cents/100), initial=0) < 1e-7, 'Finer-than-cent prices: ask coordinator'
                day = ((t//10**6 - lo)//86400).astype(int)
                for d in np.unique(day):
                    mask = day == d
                    pp, qq, tt = cents[mask], q[mask], t[mask]
                    a = daily[d]
                    a['records'] += len(pp)
                    hist_add(a['price_hist'], pp)
                    series = np.r_[prev_p,pp] if prev_day == d else pp
                    changes = np.abs(np.diff(series))
                    hist_add(a['diff_hist'], changes)
                    a['pairs'] += len(changes)
                    nz = changes[changes>0]
                    if len(nz) and (a['tick_cents'] is None or int(nz.min()) < a['tick_cents']):
                        a['tick_cents'] = int(nz.min())
                        j = int(np.flatnonzero(changes == a['tick_cents'])[0])
                        a['example'] = [int(series[j]), int(series[j+1])]
                    prev_day, prev_p = int(d), int(pp[-1])
                    sec = ((tt//10**6 - lo) % 86400).astype(int)
                    a['qty'] += np.bincount(sec, weights=qq, minlength=86400)
                    a['notional'] += np.bincount(sec, weights=pp/100*qq, minlength=86400)
                    a['sec_count'] += np.bincount(sec, minlength=86400)
                    if len(first_rows) < 6:
                        first_rows.extend([int(x) for x in pp[:6-len(first_rows)]])
                if int(raw[-1])*(1 if unit == 'us' else 1000) >= hi*10**6:
                    reached_end = True
                    break
    assert reached_end and all(a['records']>0 and a['tick_cents'] is not None for a in daily), 'Missing complete sample day: ask coordinator'
    ticks = Counter(a['tick_cents'] for a in daily)
    modes = sorted(k for k,v in ticks.items() if v == max(ticks.values()))
    assert len(modes)==1, 'Ambiguous daily tick mode: ask coordinator'
    tick = modes[0]
    vwap_diffs, daily_rows, recon = [], [], []
    cache_path = ROOT / 'derived/all_months_v1/prices' / month / f'{market}.parquet'
    cache = pd.read_parquet(cache_path, columns=['grid_us','agg_count','vwap1'])
    cache_day = (cache.grid_us.to_numpy(np.int64)//10**6 - lo)//86400
    audit_path = ROOT / 'derived/full_trade_audit_v1' / f'{market}_{month}_daily.csv'
    audit = pd.read_csv(audit_path) if audit_path.exists() else None
    for i,a in enumerate(daily):
        price_hist.update(a['price_hist']); diff_hist.update(a['diff_hist'])
        active = a['qty'] > 0
        vv = a['notional'][active]/a['qty'][active]
        vwap_diffs.append(abs(np.diff(vv)))
        mask = cache_day == i
        cc = cache.agg_count.to_numpy(np.int64)[mask]
        assert len(cc)==86400
        count_delta = int(cc.sum())-a['records']
        sec_delta = int(np.max(abs(cc-a['sec_count'])))
        cv = cache.vwap1.to_numpy(float)[mask]
        assert np.array_equal(np.isfinite(cv), active)
        vwap_error = float(np.max(abs(cv[active]-vv)))
        archived = int(audit.loc[audit.date.str[:10] == a['date'],'agg_records'].sum()) if audit is not None else None
        assert count_delta == sec_delta == 0
        assert archived is None or archived == a['records']
        assert vwap_error < 1e-6
        recon.append(dict(market=market,year=year,date=a['date'],raw_agg_records=a['records'],
                          cache_agg_records=int(cc.sum()),daily_audit_agg_records=archived,
                          raw_minus_cache=-count_delta,max_second_count_difference=sec_delta,
                          max_vwap_absolute_error_USDT=vwap_error,pass_check=True,
                          cache_source=str(cache_path),audit_source=str(audit_path) if audit is not None else 'unavailable; exact per-second cache reconciliation'))
        daily_rows.append(dict(market=market,year=year,date=a['date'],agg_records=a['records'],
                               adjacent_pairs=a['pairs'],tick_USDT=a['tick_cents']/100,
                               active_seconds=int(active.sum()),vwap_adjacent_pairs=len(vv)-1,
                               example_price_1_USDT=a['example'][0]/100,example_price_2_USDT=a['example'][1]/100))
    median = float(hist_quantile(price_hist,[.5])[0]/100)
    nz_hist = Counter({k:v for k,v in diff_hist.items() if k>0})
    quant = hist_quantile(nz_hist,[.5,.9,.99])/100
    vq = np.quantile(np.concatenate(vwap_diffs), [.5,.9], method='linear')
    n, pairs = sum(price_hist.values()), sum(diff_hist.values())
    assert pairs == n-days
    zero, one, gt = diff_hist[0],diff_hist[tick],sum(v for k,v in diff_hist.items() if k>tick)
    lt = sum(v for k,v in diff_hist.items() if 0<k<tick)
    assert zero+one+gt+lt == pairs
    result = dict(market=market,year=year,sample_start_utc=f'{month}-01',sample_end_utc_exclusive=f'{month}-{days+1:02}',
                  sample_days=days,agg_trade_records=n,median_trade_price_USDT=median,tick_USDT=tick/100,
                  tick_bp=tick/100/median*10000,daily_ticks_USDT=json.dumps({a['date']:a['tick_cents']/100 for a in daily}),
                  daily_tick_consistent=len(ticks)==1,adjacent_trade_pairs=pairs,zero_change_share=zero/pairs,
                  one_tick_share=one/pairs,greater_than_one_tick_share=gt/pairs,positive_below_tick_share=lt/pairs,
                  nonzero_trade_pairs=sum(nz_hist.values()),vwap_adjacent_pairs=sum(len(x) for x in vwap_diffs),
                  active_seconds=sum(a['active_seconds'] for a in daily_rows),vwap_abs_q50_bp=float(vq[0]/median*10000),
                  vwap_abs_q90_bp=float(vq[1]/median*10000))
    for label,v in zip(['q50','q90','q99'],quant):
        result[f'nonzero_abs_{label}_USDT']=float(v)
        result[f'nonzero_abs_{label}_bp']=float(v/median*10000)
    after = path.stat()
    assert (before.st_size,before.st_mtime_ns)==(after.st_size,after.st_mtime_ns)
    meta = dict(market=market,year=year,job_id=os.environ['SLURM_JOB_ID'],task_id=os.environ.get('SLURM_ARRAY_TASK_ID'),
                elapsed_seconds=time.time()-tic,source=str(path),manifest=str(manifest),source_bytes=before.st_size,
                source_mtime_ns=before.st_mtime_ns,source_stat_unchanged=True,zip_member=member,zip_members=members,
                has_header=header,timestamp_units=sorted(units),scanned_rows_including_chunk_past_week=scanned,
                full_month_scanned=False,zip_crc_complete=False,backward_timestamps=backward,nonincreasing_ids=bad_id,
                code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),first_prices_cents=first_rows,
                output_rows=1,checks_passed=True)
    stem = f'{market}_{year}' + ('_pilot' if pilot else '')
    pd.DataFrame([result]).to_csv(OUT/'parts'/f'{stem}.csv',index=False)
    pd.DataFrame(daily_rows).to_csv(OUT/'parts'/f'{stem}_daily.csv',index=False)
    pd.DataFrame(recon).to_csv(OUT/'parts'/f'{stem}_reconciliation.csv',index=False)
    (OUT/'parts'/f'{stem}_metadata.json').write_text(json.dumps(meta,indent=2))
    print(json.dumps(result),flush=True)
    print(json.dumps(meta),flush=True)

if __name__ == '__main__':
    assert 'SLURM_JOB_ID' in os.environ, 'Calculation requires Slurm'
    a=argparse.ArgumentParser();a.add_argument('--task',type=int);a.add_argument('--days',type=int,default=7);a.add_argument('--pilot',action='store_true')
    args=a.parse_args()
    run(args.task if args.task is not None else int(os.environ['SLURM_ARRAY_TASK_ID']),args.days,args.pilot)
