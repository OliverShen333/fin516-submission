# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import sys
sys.path.insert(0,_fin_config.resolve('repo', 'code/oos2026'))
"""Causal last-VWAP endpoint returns. One array task reads one DEV month, writes K5 and K1."""
import os, sys, json, time, resource
from pathlib import Path
sys.path.insert(0, _fin_config.resolve('legacy', 'scripts'))
import numpy as np
import pandas as pd
from signal_io import load_dev, DEV_MONTHS, ROOT
H = [1, 5, 10, 30, 60]
OUT = ROOT / os.environ.get('LAGS_OUT', 'lags_v4')
PRICE = Path(_fin_config.resolve('data', 'derived/stage2_rms_full_v1/features'))

def prices(k):
    cols = ['clock', 'spot', 'perp']
    d = pd.read_parquet(PRICE / f'{DEV_MONTHS[k]}.parquet', columns=cols)
    if k:
        d = pd.concat([pd.read_parquet(PRICE / f'{DEV_MONTHS[k-1]}.parquet', columns=cols).tail(320), d], ignore_index=True)
    if k+1 < len(DEV_MONTHS):
        d = pd.concat([d, pd.read_parquet(PRICE / f'{DEV_MONTHS[k+1]}.parquet', columns=cols).head(60)], ignore_index=True)
    return d

def main(k):
    begin = time.perf_counter(); mo = DEV_MONTHS[k]
    ev = load_dev(['event_id', 'start'], [mo]); d = prices(k)
    clock = d.clock.to_numpy(); lp = np.log(d[['spot', 'perp']].to_numpy()) * 1e4
    ix = np.searchsorted(clock, ev.start.to_numpy())
    assert np.array_equal(clock[ix], ev.start.to_numpy()), 'event start / clock alignment'
    assert np.isfinite(lp[ix]).all(), 'both markets have VWAP at event start'
    grid = np.arange(len(d))[:, None]
    last = np.maximum.accumulate(np.where(np.isfinite(lp), grid, -1), axis=0)
    assert (last <= grid).all(), 'CAUSAL: fill source never follows endpoint'
    filled = lp[last.clip(0), np.arange(2)]
    filled[last < 0] = np.nan
    outputs = {K: {'event_id': ev.event_id.to_numpy()} for K in [5, 1]}
    rng = np.random.default_rng(20261201+k)
    sample = rng.choice(len(ev), min(200, len(ev)), replace=False)
    qc = {'month': mo, 'events': len(ev), 'checks': {}, 'horizons': {}}
    for h in H:
        pos = ix[:, None] + np.arange(-5, 2)[None, :] * h
        inside = (pos >= 0) & (pos < len(d)); safe = pos.clip(0, len(d)-1)
        source = last[safe]; age = safe[:, :, None] - source
        available = inside[:, :, None] & (source >= 0)
        vals = filled[safe]; vals = np.where(available, vals, np.nan)
        valid_target = inside[:, 6]
        assert (source[valid_target, 6] >= ix[valid_target, None]).all(), 'CAUSAL: target source >= event t'
        assert (source <= safe[:, :, None]).all(), 'CAUSAL: endpoint fill source <= endpoint'
        returns = np.diff(vals, axis=1)
        amax = np.where(available[:, :5], age[:, :5], 32767).max(1).clip(0, 32767).astype('int16')
        tage = np.where(available[:, 6], age[:, 6], 32767).clip(0, 32767).astype('int16')
        cols = {}
        for lag in range(1, 6):
            for j, leg in enumerate('sp'):
                cols[f'{leg}{lag}_h{h}'] = returns[:, 5-lag, j].astype('float64')
        for j, leg in enumerate('sp'):
            cols[f'y{leg}_h{h}'] = returns[:, 5, j].astype('float64')
            cols[f'age_max_{leg}_h{h}'] = amax[:, j]
            cols[f'tage_{leg}_h{h}'] = tage[:, j]
            cols[f'tzero_{leg}_h{h}'] = valid_target & (tage[:, j] == h)
        for q in sample:
            naive_vals = np.full((7, 2), np.nan); naive_age = np.full((7, 2), 32767)
            for n, endpoint in enumerate(pos[q]):
                if endpoint < 0 or endpoint >= len(d): continue
                for j in range(2):
                    z = int(endpoint)
                    while z >= 0 and not np.isfinite(lp[z, j]): z -= 1
                    if z >= 0:
                        naive_vals[n, j] = lp[z, j]; naive_age[n, j] = endpoint-z
            assert np.array_equal(naive_age, np.where(available[q], age[q], 32767))
            assert np.allclose(np.diff(naive_vals, axis=0), returns[q], atol=1e-6, rtol=0, equal_nan=True)
        masks = {}
        for K in [5, 1]:
            mask = (available[:, :5] & (age[:, :5] <= K)).all((1, 2))
            masks[K] = mask
            outputs[K].update(cols); outputs[K][f'hist_ok_h{h}'] = mask
        assert (~masks[1] | masks[5]).all()
        qc['horizons'][h] = {'K5_hist_ok': int(masks[5].sum()), 'K1_hist_ok': int(masks[1].sum()), 'beyond_sample_end': int((~valid_target).sum())}
    for h in H:
        a = outputs[1][f'hist_ok_h{h}'] & outputs[1]['hist_ok_h1']
        b = outputs[5][f'hist_ok_h{h}'] & outputs[5]['hist_ok_h1']
        assert (~a | b).all(), 'K1 qualified subset of K5'
    for K in [5, 1]:
        dest = OUT / f'K{K}'; dest.mkdir(parents=True, exist_ok=True)
        path = dest / f'{mo}.parquet'
        assert not path.exists() or (k==12 and os.environ.get('REBUILD_APPROVED_PILOT')=='1'), f'output already exists: {path}'
        pd.DataFrame(outputs[K]).to_parquet(path, index=False)
    qc['checks'] = dict(causal_sources=True, naive_200=True, K1_subset_K5=True, event_clock_alignment=True)
    qc['naive_events'] = len(sample); qc['elapsed_s'] = time.perf_counter()-begin
    qc['peak_rss_mb'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
    (OUT/'qc').mkdir(exist_ok=True)
    (OUT/'qc'/f'{mo}.json').write_text(json.dumps(qc, indent=2))
    print(json.dumps(qc), flush=True)

if False:
    main(int(sys.argv[1]) if len(sys.argv)>1 else int(os.environ['SLURM_ARRAY_TASK_ID']))

# Authorized date/path adapters. The main endpoint arithmetic above is unchanged.
from safety import validate,audit,months_between
DEV_MONTHS=months_between('2020-01','2026-11')
OUT=ROOT/'wf_v30_oos2026/lags'
def load_dev(columns=None,months=None):
    validate('oos2026',months)
    paths=[ROOT/('lockbox_'+m[:4])/(m+'.parquet') for m in months]
    audit(ROOT/'wf_v30_oos2026','lag_events_'+months[0],'oos2026',months,paths)
    return pd.concat([pd.read_parquet(p,columns=columns) for p in paths],ignore_index=True)
def prices(k):
    mo=DEV_MONTHS[k];months=[mo]
    if k and DEV_MONTHS[k-1]>='2025-01':months.insert(0,DEV_MONTHS[k-1])
    if k+1<len(DEV_MONTHS):months.append(DEV_MONTHS[k+1])
    validate('oos2026',months)
    audit(ROOT/'wf_v30_oos2026','lag_prices_'+mo,'oos2026',months,[PRICE/(m+'.parquet') for m in months])
    cols=['clock','spot','perp'];parts=[]
    for m in months:
        d=pd.read_parquet(PRICE/(m+'.parquet'),columns=cols)
        parts.append(d.tail(320) if m<mo else d.head(60) if m>mo else d)
    return pd.concat(parts,ignore_index=True)
if __name__=='__main__':
    for mo in sys.argv[1].split(','):main(DEV_MONTHS.index(mo))
