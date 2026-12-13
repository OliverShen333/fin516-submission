"""Record actual local 2026 archive SHA256 values without network access."""
from stage_io import frame as _atomic_frame, text as _atomic_text
import argparse
import json
from pathlib import Path
from raw_inputs import checksum, manifest, raw_path


def build(output):
    receipts = []
    for record in manifest():
        if not record['date'].startswith('2026-'):
            continue
        path = raw_path(record)
        row = dict(record, size=path.stat().st_size, sha256=checksum(path), receipt_status='local_sha256_only')
        sidecar = path.with_suffix(path.suffix + '.CHECKSUM')
        if sidecar.exists():
            assert sidecar.read_text().split()[0] == row['sha256'], str(path)
            row['receipt_status'] = 'exchange_checksum_verified'
        receipts.append(row)
        print(row['date'], row['dataset'], row['sha256'], flush=True)
    assert len({(r['dataset'], r['date'][:7]) for r in receipts}) == 33
    output.parent.mkdir(parents=True, exist_ok=True)
    _atomic_text(output,json.dumps(receipts, indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    build(parser.parse_args().output)
