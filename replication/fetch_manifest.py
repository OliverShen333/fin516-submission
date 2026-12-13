"""Enumerate the public Binance archives used by the pipeline.

Writes a JSON list (dataset, date, url, size, path, sha256) in the layout used
by raw_data_manifest.json and by code/01_data/raw_inputs.py: the local path is
the URL path below data.binance.vision/data/. Size comes from a HEAD request and
sha256 from the archive's neighboring .CHECKSUM file. Nothing is downloaded
except those small checksum files; acquire.py downloads and verifies the ZIPs.

November 2026 spot trades are listed as 30 daily archives (the shipped
raw_data_manifest.json does the same). Pass --spot-2026-11 monthly to list the
monthly archive instead, which the exchange now also publishes.
"""
from pathlib import Path
import argparse
import calendar
import json
import time
import requests
import config

BASE = 'https://data.binance.vision/data/'
parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('--output', type=Path, default=config.DATA_DIR / 'manifests/through_2026-11.json')
parser.add_argument('--spot-2026-11', choices=['daily', 'monthly'], default='daily')
parser.add_argument('--pause', type=float, default=0.2, help='seconds between requests')
args = parser.parse_args()
session = requests.Session()
records = []


def add(dataset, date, rel):
    url = BASE + rel
    head = session.head(url, timeout=60)
    head.raise_for_status()
    checksum = session.get(url + '.CHECKSUM', timeout=60)
    checksum.raise_for_status()
    records.append(dict(dataset=dataset, date=date, url=url, size=int(head.headers['Content-Length']),
                        path='binance/' + rel, sha256=checksum.text.split()[0].lower()))
    time.sleep(args.pause)


for year in range(2020, 2027):
    for month in range(1, 13 if year < 2026 else 12):
        date = f'{year}-{month:02d}'
        for dataset, archive, kind in [('binance_spot_aggTrades', 'spot', 'aggTrades'),
                                       ('binance_perp_aggTrades', 'futures/um', 'aggTrades'),
                                       ('binance_funding', 'futures/um', 'fundingRate')]:
            if dataset == 'binance_spot_aggTrades' and date == '2026-11' and args.spot_2026_11 == 'daily':
                for day in range(1, calendar.monthrange(year, month)[1] + 1):
                    add(dataset, f'{date}-{day:02d}',
                        f'{archive}/daily/{kind}/BTCUSDT/BTCUSDT-{kind}-{date}-{day:02d}.zip')
            else:
                add(dataset, date, f'{archive}/monthly/{kind}/BTCUSDT/BTCUSDT-{kind}-{date}.zip')
args.output.parent.mkdir(parents=True, exist_ok=True)
with args.output.open('x') as f:
    json.dump(records, f, indent=2)
print('Created', args.output, 'with', len(records), 'archives and', sum(r['size'] for r in records), 'compressed bytes')
