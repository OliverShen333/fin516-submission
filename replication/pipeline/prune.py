"""Remove receipt-verified generated data after a completed final comparison.

This terminal cleanup deliberately keeps results, logs, environments and receipts.
The comparison verdict does not affect eligibility.
It cannot reduce the production peak before the last raw-data consumers finish.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import importlib.util

_spec = importlib.util.spec_from_file_location('receipt_outputs', Path(__file__).with_name('receipt_outputs.py'))
_outputs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_outputs)


def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def prune(root):
    root = root.resolve()
    receipts = root/'work/receipts'
    final = list(receipts.glob('comparison.*.json'))
    if not final or any(json.loads(p.read_text())['status'] != 'succeeded' for p in final):
        raise RuntimeError('Pruning requires successful final comparison receipts')
    recorded = {}
    for receipt in sorted(receipts.glob('*.json')):
        item = json.loads(receipt.read_text())
        for name, metadata in item.get('outputs', {}).items():
            # Receipts from several stages may include a shared output tree.
            # The last modification is accepted only if at least one receipt
            # records the actual bytes; hashes remain in the deletion manifest.
            recorded.setdefault(name, []).append(metadata)
    candidates, retained = [], []
    for name, versions in sorted(recorded.items()):
        path = root/name
        if _outputs.is_staging(name) or not name.startswith('data/') or not path.exists():
            continue
        if not path.resolve().is_relative_to(root/'data') or any(p.is_symlink() for p in [path, *path.parents]):
            retained.append(dict(path=name, reason='input link or path escape'))
            continue
        actual = dict(bytes=path.stat().st_size, sha256=digest(path))
        if actual not in versions:
            raise RuntimeError('Generated output changed since receipt: '+name)
        candidates.append(dict(path=name, **actual))
    report = dict(policy='terminal receipt-verified generated data only',
                  deleted=candidates, retained=retained,
                  bytes_reclaimed=sum(p['bytes'] for p in candidates),
                  status='planned', resume_requires_fresh_run=True)
    target = root/'work/prune.json'
    temporary = target.with_suffix('.tmp')
    temporary.write_text(json.dumps(report, indent=2)+'\n')
    temporary.replace(target)
    for item in candidates:
        (root/item['path']).unlink()
    report['status'] = 'completed'
    temporary.write_text(json.dumps(report, indent=2)+'\n')
    temporary.replace(target)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-root', type=Path, required=True)
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):
        parser.error('Pruning and verification require Slurm')
    print(json.dumps(prune(args.run_root), indent=2))


if __name__ == '__main__':
    main()
