"""Raw-only Binance archive resolution and manifest generation (no downloads)."""
from stage_io import frame as _atomic_frame, text as _atomic_text
from pathlib import Path
import argparse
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
    registered = json.loads((PACKAGE/'raw_data_manifest.json').read_text())
    order = ['binance_spot_aggTrades', 'binance_perp_aggTrades', 'binance_funding']
    rows = []
    for row in sorted(registered, key=lambda r: (r['date'][:7], order.index(r['dataset']), r['date'])):
        if row['date'][:7] > through:
            continue
        path = raw_path(row)
        if path.stat().st_size != row['size']:
            raise ValueError(f'Wrong registered byte count for {path}: expected {row["size"]}')
        if verify and checksum(path) != row['sha256']:
            raise ValueError(f'Recorded archive checksum mismatch: {path} (expected {row["sha256"]})')
        rows.append(dict(row, receipt_status='recorded_sha256_verified' if verify else 'unchecked'))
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
