"""Create the exact monthly public Binance URL list and record Content-Length.

This performs HEAD requests only. acquire.py downloads and verifies the ZIPs.
"""
from pathlib import Path
import argparse
import datetime
import json
import requests
import config

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output', type=Path, default=config.DATA_DIR / 'manifests/through_2026-11.json')
args = parser.parse_args()
records = []
for year in range(2020, 2027):
    for month in range(1, 13 if year < 2026 else 12):
        date = f'{year}-{month:02d}'
        for market, archive in [('spot','spot'), ('perp','futures/um')]:
            name = f'BTCUSDT-aggTrades-{date}.zip'
            url = f'https://data.binance.vision/data/{archive}/monthly/aggTrades/BTCUSDT/{name}'
            r = requests.head(url, timeout=60)
            r.raise_for_status()
            records.append(dict(dataset=f'binance_{market}_aggTrades', date=date,
                                path=f'binance/{market}/aggTrades/{name}', url=url, size=int(r.headers['Content-Length'])))
        name = f'BTCUSDT-fundingRate-{date}.zip'
        url = f'https://data.binance.vision/data/futures/um/monthly/fundingRate/BTCUSDT/{name}'
        r = requests.head(url, timeout=60)
        r.raise_for_status()
        records.append(dict(dataset='binance_funding', date=date,
                            path=f'binance/perp/fundingRate/{name}', url=url, size=int(r.headers['Content-Length'])))
args.output.parent.mkdir(parents=True, exist_ok=True)
with args.output.open('x') as f:
    json.dump(records, f, indent=2)
print('Created', args.output, 'with', len(records), 'archives and', sum(r['size'] for r in records), 'compressed bytes')
