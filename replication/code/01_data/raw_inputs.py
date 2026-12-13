"""Raw-only Binance archive resolution and manifest generation (no downloads)."""
from stage_io import frame as _atomic_frame, text as _atomic_text
from pathlib import Path
import argparse
import calendar
import hashlib
import json
import os
import sys

PACKAGE = next(p for p in Path(__file__).resolve().parents if (p / 'config.py').is_file())
sys.path.insert(0, str(PACKAGE))
import config


def raw_root():
    return Path(os.environ.get('FIN516_RAW_ROOT') or os.environ.get('FIN516_RAW_DIR') or
                str(getattr(config, 'RAW_DIR', getattr(config, 'RAW_ROOT', config.DATA_DIR / 'raw')))).resolve()


def raw_path(row):
    root = raw_root()
    path = (root / row['path']).resolve()
    if not path.is_relative_to(root):
        raise ValueError('Archive path escapes FIN516_RAW_ROOT: ' + row['path'])
    if not path.is_file():
        raise FileNotFoundError('Missing raw archive: ' + str(path))
    return path


def manifest(through='2026-11'):
    path = config.DATA_DIR / 'manifests' / ('all.json' if through < '2026' else 'through_2026-11.json')
    if not path.exists():
        raise FileNotFoundError('Generate this run manifest first: python replication/code/01_data/raw_inputs.py --through ' + through)
    return [r for r in json.loads(path.read_text()) if r['date'][:7] <= through]


def checksum(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def make_manifest(through, verify=True):
    rows = []
    expected = {}
    for receipt_file in [PACKAGE/'raw_data_manifest.json', Path(__file__).parent/'inputs/raw_receipts_2026.json']:
        if receipt_file.is_file():
            for receipt in json.loads(receipt_file.read_text()):
                if receipt.get('sha256'):
                    expected[receipt['path']] = receipt['sha256']
    # The URL layout is also the local layout. No old manifests are read.
    for year in range(2020, int(through[:4]) + 1):
        for month in range(1, 13):
            date = f'{year}-{month:02}'
            if date > through:
                continue
            for dataset, subdir, kind in [('binance_spot_aggTrades', 'spot/monthly', 'aggTrades'),
                                           ('binance_perp_aggTrades', 'futures/um/monthly', 'aggTrades'),
                                           ('binance_funding', 'futures/um/monthly', 'fundingRate')]:
                rel = f'binance/{subdir}/{kind}/BTCUSDT/BTCUSDT-{kind}-{date}.zip'
                row = dict(dataset=dataset, date=date, path=rel,
                           url='https://data.binance.vision/data/' + rel.removeprefix('binance/'))
                candidates = [row]
                if not (raw_root() / rel).is_file() and kind == 'aggTrades':
                    candidates = []
                    for day in range(1, calendar.monthrange(year, month)[1]+1):
                        date_day = f'{date}-{day:02}'
                        daily_rel = rel.replace('/monthly/', '/daily/').replace(f'-{date}.zip', f'-{date_day}.zip')
                        candidates.append(dict(dataset=dataset, date=date_day, path=daily_rel,
                                               url='https://data.binance.vision/data/' + daily_rel.removeprefix('binance/'),
                                               granularity='daily', logical_month=date))
                for candidate in candidates:
                    path = raw_path(candidate)
                    candidate['size'] = path.stat().st_size
                    if verify:
                        candidate['sha256'] = checksum(path)
                        recorded = expected.get(candidate['path'])
                        if recorded is not None and recorded != candidate['sha256']:
                            raise ValueError('Recorded archive checksum mismatch: ' + str(path))
                        sidecar = path.with_suffix(path.suffix + '.CHECKSUM')
                        if sidecar.exists():
                            exchange = sidecar.read_text().split()[0]
                            if exchange != candidate['sha256']:
                                raise ValueError('Exchange checksum mismatch: ' + str(path))
                            candidate['receipt_status'] = 'exchange_checksum_verified'
                        else:
                            candidate['receipt_status'] = 'recorded_sha256_verified' if recorded else 'local_sha256_only'
                    rows.append(candidate)
    out = config.DATA_DIR / 'manifests'
    out.mkdir(parents=True, exist_ok=True)
    for name, subset in [('all.json', [r for r in rows if r['date'] < '2026']), ('through_2026-11.json', rows)]:
        target = out / name
        temporary = target.with_suffix('.tmp')
        _atomic_text(temporary,json.dumps(subset, indent=2) + '\n')
        temporary.replace(target)
    _atomic_text(out/'raw_inventory.json', json.dumps(dict(version=1, raw_root=str(raw_root()),
                 logical_inputs=len({(r['dataset'],r['date'][:7]) for r in rows}),
                 files=rows, checksums_verified=verify), indent=2)+'\n')
    print(json.dumps(dict(archives=len(rows), bytes=sum(r['size'] for r in rows), verified=verify)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--through', default='2026-11')
    parser.add_argument('--no-checksum', action='store_true', help='Diagnostic only; production uses checksum verification')
    args = parser.parse_args()
    make_manifest(args.through, not args.no_checksum)
