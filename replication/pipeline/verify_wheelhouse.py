"""Verify every vendored Python wheel against the general-model stage recorded SHA256 list."""
import hashlib
import json
import argparse
import os
from pathlib import Path

P = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--wheelhouse', type=Path, default=os.environ.get('FIN516_WHEELHOUSE'))
args = parser.parse_args()
if args.wheelhouse is None:
    parser.error('--wheelhouse or FIN516_WHEELHOUSE must name the downloaded wheel directory')
wheelhouse = args.wheelhouse
expected = json.loads((P / "pipeline/torch_wheel_hashes.json").read_text())
actual_names = {p.name for p in wheelhouse.glob("*.whl")}
if actual_names != set(expected):
    raise SystemExit(f"Wheelhouse membership differs: missing={set(expected)-actual_names}, extra={actual_names-set(expected)}")
for name, digest in expected.items():
    actual = hashlib.sha256((wheelhouse / name).read_bytes()).hexdigest()
    if actual != digest:
        raise SystemExit(f"SHA256 mismatch: {name}")
print(f"Verified {len(expected)} offline wheels")
