"""Count raw aggTrade rows by UTC day, without requiring kline archives.

Raw record counts intentionally include exact duplicates/replays; the price
constructor separately counts deduplicated prints as agg_count.
"""
from stage_io import frame as _atomic_frame, text as _atomic_text
import argparse
import json
import time
import zipfile
import numpy as np
import pandas as pd
from raw_inputs import config, manifest, raw_path


def build(month, market=None):
    output = config.DATA_DIR / 'derived/full_trade_audit_v1'
    output.mkdir(parents=True, exist_ok=True)
    left = pd.Timestamp(month + '-01', tz='UTC')
    right = left + pd.offsets.MonthBegin()
    days = pd.date_range(left, right, inclusive='left', freq='D')
    for market in ([market] if market else ['spot', 'perp']):
        tic = time.monotonic()
        rows = [r for r in manifest(month) if r['dataset'] == f'binance_{market}_aggTrades' and r['date'].startswith(month)]
        assert rows
        counts = np.zeros(len(days), dtype=np.int64)
        for row in sorted(rows, key=lambda r:r['date']):
            source = raw_path(row)
            with zipfile.ZipFile(source) as archive:
                names = [n for n in archive.namelist() if n.endswith('.csv')]
                canonical = f'BTCUSDT-aggTrades-{month}.csv'
                member = canonical if canonical in names else names[0]
                with archive.open(member) as stream:
                    header = not stream.readline().decode().split(',')[0].isdigit()
                with archive.open(member) as stream:
                    for chunk in pd.read_csv(stream, header=None, skiprows=int(header), usecols=[5], chunksize=500000):
                        stamps = chunk.iloc[:, 0].to_numpy(np.int64)
                        times = stamps * (1 if market == 'spot' and month >= '2025-01' else 1000)
                        day = (times - left.value // 1000) // 86400000000
                        assert ((day >= 0) & (day < len(days))).all()
                        counts += np.bincount(day, minlength=len(days))
        table = pd.DataFrame(dict(date=days.strftime('%Y-%m-%d'), agg_records=counts))
        _atomic_frame(table,'to_csv',output / f'{market}_{month}_daily.csv', index=False)
        print(json.dumps(dict(month=month, market=market, rows=int(counts.sum()), elapsed_seconds=time.monotonic()-tic)), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('month')
    parser.add_argument('--market', choices=['spot','perp'])
    args = parser.parse_args()
    build(args.month, args.market)
