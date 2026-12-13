"""Read small Binance funding ZIPs; write descriptive source cells, never the ledger.

FIN516_RAW_ROOT names the read-only archive root; FIN516_DATA_DIR is writable. No downloads, training,
event joins or large reads. The existing derived funding file is an independent
cross-check. Writes funding_stats.csv and its source audit under FIN516_RESULTS_DIR.
"""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
_fin_sys.path.insert(0, str(_fin_package / "code/01_data"))
from stage_io import frame as _atomic_frame, text as _atomic_text
import hashlib
import json
import math
import os
from pathlib import Path
import zipfile
import statistics

import numpy as np
import pandas as pd

from raw_inputs import raw_path
HERE = _fin_config.RESULTS_DIR / '2026-12-06_data_summary'
HERE.mkdir(parents=True,exist_ok=True)
PERIODS = {'P1': ('2021-01-01', '2022-07-08'),
           'P2': ('2022-07-08', '2023-03-22'),
           'P3': ('2023-03-22', '2026-01-01'),
           '2026': ('2026-01-01', '2026-12-01')}


def main():
    root = _fin_config.DATA_DIR
    manifest = root / 'manifests/through_2026-11.json'
    records = [r for r in json.loads(manifest.read_text())
               if r['dataset'] == 'binance_funding' and '2021-01' <= r['date'] <= '2026-11']
    expected_months = pd.period_range('2021-01', '2026-11', freq='M').astype(str).tolist()
    assert sorted(r['date'] for r in records) == expected_months
    frames, sources = [], []
    for r in sorted(records, key=lambda r: r['date']):
        path = raw_path(r)
        with zipfile.ZipFile(path) as z:
            assert z.testzip() is None, path
            names = [n for n in z.namelist() if n.endswith('.csv')]
            assert len(names) == 1, path
            d = pd.read_csv(z.open(names[0]))
        t = pd.to_datetime(d.calc_time, unit='ms', utc=True)
        assert (t.dt.strftime('%Y-%m') == r['date']).all()
        assert (d.funding_interval_hours == 8).all()
        frames.append(d)
        sources.append(dict(month=r['date'], path='raw/' + r['path'], rows=len(d),
                            sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    data = pd.concat(frames, ignore_index=True).sort_values('calc_time')
    assert data.calc_time.is_unique and np.isfinite(data.last_funding_rate).all()
    times = pd.to_datetime(data.calc_time, unit='ms', utc=True)
    expected = pd.date_range('2021-01-01', '2026-12-01', freq='8h', inclusive='left', tz='UTC')
    # Binance records the actual calculation time a few milliseconds after the
    # nominal settlement boundary. Check the slot, preserving original timestamps.
    assert np.array_equal(times.dt.floor('8h').to_numpy(), expected.to_numpy())
    derived_path = 'derived/signal_dataset_v1/ext2026/funding_ext2026.parquet'
    derived = pd.read_parquet(root / derived_path)
    derived = derived[derived.calc_time.isin(data.calc_time)].sort_values('calc_time')
    assert np.array_equal(derived.calc_time.to_numpy(), data.calc_time.to_numpy())
    error = float(np.max(np.abs(derived.funding_bps.to_numpy() - data.last_funding_rate.to_numpy() * 1e4)))
    assert error <= 1e-12
    output, summary_errors = [], []
    for period, (lo, hi) in PERIODS.items():
        mask = (times >= pd.Timestamp(lo, tz='UTC')) & (times < pd.Timestamp(hi, tz='UTC'))
        values = data.loc[mask, 'last_funding_rate'].to_numpy() * 1e4
        days = int(times[mask].dt.normalize().nunique())
        assert days == (pd.Timestamp(hi) - pd.Timestamp(lo)).days
        assert len(values) == 3 * days
        q10, median, q90 = np.quantile(values, [.1, .5, .9], method='linear')
        # Independently aggregate the derived series with stdlib arithmetic and
        # explicit order-statistic interpolation, rather than numpy quantile.
        lo_ms = pd.Timestamp(lo, tz='UTC').value // 1_000_000
        hi_ms = pd.Timestamp(hi, tz='UTC').value // 1_000_000
        ref = sorted(derived.loc[(derived.calc_time >= lo_ms) & (derived.calc_time < hi_ms), 'funding_bps'].tolist())
        def quantile(q):
            pos = (len(ref) - 1) * q
            j = math.floor(pos)
            return ref[j] + (pos - j) * (ref[min(j + 1, len(ref) - 1)] - ref[j])
        independent = [math.fsum(ref) / len(ref), statistics.median(ref), quantile(.1), quantile(.9)]
        assert len(ref) == len(values)
        delta = max(abs(a - b) for a, b in zip(independent, [np.mean(values), median, q10, q90]))
        assert delta <= 1e-12
        summary_errors.append(delta)
        output.append(dict(period=period, start_utc=lo, end_exclusive_utc=hi,
                           n=len(values), days=days, mean=float(np.mean(values)),
                           median=median, q10=q10, q90=q90))
    _atomic_frame(pd.DataFrame(output),'to_csv',HERE / 'funding_stats.csv', index=False, float_format='%.17g')
    audit = dict(manifest='manifests/through_2026-11.json',
                 manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
                 grain='one settled funding rate per eight hours; equal settlement weights',
                 units='bp per 8 hours = raw rate * 10000',
                 quantiles='linear interpolation (numpy method=linear)',
                 duplicate_settlements=0, missing_slots=0, rows=len(data),
                 schedule_check='one timestamp in each nominal eight-hour UTC slot; actual milliseconds preserved',
                 derived_crosscheck=derived_path, max_abs_bp_difference=error, sources=sources)
    audit['independent_summary_check'] = 'derived funding series; stdlib fsum, median and explicit linear order-statistic interpolation'
    audit['max_abs_summary_difference_bp'] = max(summary_errors)
    _atomic_text(HERE / 'funding_stats_check.json',json.dumps(audit, indent=2) + '\n')
    print(pd.DataFrame(output).to_string(index=False))


if __name__ == '__main__':
    main()
