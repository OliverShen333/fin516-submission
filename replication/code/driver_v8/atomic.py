"""Atomic tabular writes constrained to the configured writable run roots."""
import os
from pathlib import Path
import tempfile

import config


def _write(path, writer):
    path = Path(path)
    destination = path.resolve()
    roots = [Path(p).resolve() for p in [config.DATA_DIR, config.RESULTS_DIR, config.WORK_DIR, config.PAPER_DIR]]
    if not any(destination.is_relative_to(root) for root in roots):
        raise ValueError(f'Output escapes configured writable roots: {destination}')
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix='.' + path.stem + '-', suffix=path.suffix, dir=path.parent)
    os.close(descriptor)
    try:
        writer(temporary)
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def atomic_csv(frame, path, *args, **kwargs):
    _write(path, lambda temporary: frame.to_csv(temporary, *args, **kwargs))


def atomic_parquet(frame, path, *args, **kwargs):
    _write(path, lambda temporary: frame.to_parquet(temporary, *args, **kwargs))
