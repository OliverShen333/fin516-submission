#!/usr/bin/env python3
"""Verify (and, standalone, download) the raw Binance archives listed in raw_data_manifest.csv.

The launcher and the standalone command use the same frozen archive inventory.

Contract
  manifest rows : dataset,date,url,size,path,sha256 (extra columns are ignored)
  destination   : <raw-root>/<path>
  verification  : exact byte size and SHA256 of every file
  resumable     : partial downloads are kept as <file>.part and continued with a Range request;
                  a file that already verifies is skipped, so a repeat run only re-hashes
  parallel      : 8 connections by default

Only the standard library is used. A file that fails verification is never moved into place.
Exit status is 0 only when every selected file is present and verified.

Examples
  python replication/download_raw.py --raw-root /data/fin516/raw
  python replication/download_raw.py --raw-root /data/fin516/raw --verify-only
  python replication/download_raw.py --raw-root /data/fin516/raw --limit-files 3
"""
import argparse
import csv
import fcntl
import os
import hashlib
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
CHUNK = 1 << 20
ATTEMPTS = 6


def read_manifest(path):
    with open(path, newline='') as handle:
        rows = list(csv.DictReader(handle))
    for column in ('url', 'size', 'path', 'sha256'):
        if rows and column not in rows[0]:
            raise SystemExit(f'Manifest {path} lacks column {column}')
    seen = set()
    for row in rows:
        relative = Path(row['path'])
        if relative.is_absolute() or '..' in relative.parts:
            raise SystemExit(f'Unsafe manifest path: {row["path"]}')
        if row['path'] in seen:
            raise SystemExit(f'Duplicate manifest path: {row["path"]}')
        seen.add(row['path'])
        row['size'] = int(row['size'])
    return rows


def sha256_of(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        while True:
            block = handle.read(CHUNK)
            if not block:
                return digest.hexdigest()
            digest.update(block)


def is_verified(path, row):
    return path.is_file() and path.stat().st_size == row['size'] and sha256_of(path) == row['sha256']


class Progress:
    def __init__(self, total_files, total_bytes, quiet=False):
        self.lock = threading.Lock()
        self.total_files, self.total_bytes = total_files, total_bytes
        self.files = self.bytes = 0
        self.start = time.monotonic()
        self.quiet = quiet
        self.last = 0.0

    def add_bytes(self, count):
        with self.lock:
            self.bytes += count
            self._maybe_print()

    def finish_file(self, count_bytes=0):
        with self.lock:
            self.files += 1
            self.bytes += count_bytes
            self._maybe_print(force=True)

    def _maybe_print(self, force=False):
        now = time.monotonic()
        if self.quiet or (not force and now - self.last < 15):
            return
        self.last = now
        elapsed = max(now - self.start, 1e-9)
        print(f'[download] {self.files}/{self.total_files} files, '
              f'{self.bytes / 2**30:.2f}/{self.total_bytes / 2**30:.2f} GiB, '
              f'{self.bytes / elapsed / 2**20:.1f} MiB/s', flush=True)


def fetch(row, destination, progress):
    """Serialize downloads of this archive and preserve any existing final file."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.with_name(destination.name + '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if destination.exists() or destination.is_symlink():
            return None if is_verified(destination, row) else (
                'Existing archive differs from the frozen manifest. Move it before retrying.')
        return fetch_partial(row, destination, progress)


def fetch_partial(row, destination, progress):
    """Download one file into place. Returns an error string or None."""
    partial = destination.with_name(destination.name + '.part')
    if partial.is_symlink():
        return 'Move the partial archive symlink before retrying.'
    last_error = 'unknown error'
    for attempt in range(1, ATTEMPTS + 1):
        try:
            have = partial.stat().st_size if partial.exists() else 0
            if have > row['size']:
                partial.unlink()
                have = 0
            if have < row['size']:
                request = urllib.request.Request(row['url'], headers={'User-Agent': 'fin516-download/1'})
                if have:
                    request.add_header('Range', f'bytes={have}-')
                with urllib.request.urlopen(request, timeout=60) as response:
                    if response.status == 206:
                        content_range = f'bytes {have}-{row["size"]-1}/{row["size"]}'
                        if response.headers.get('Content-Range') != content_range:
                            partial.unlink(missing_ok=True)
                            raise OSError(f'Unexpected Content-Range, expected {content_range}')
                    else:
                        have = 0
                    mode = 'ab' if have else 'wb'
                    with open(partial, mode) as out:
                        while True:
                            block = response.read(CHUNK)
                            if not block:
                                break
                            if out.tell() + len(block) > row['size']:
                                partial.unlink(missing_ok=True)
                                return f'Download exceeds the frozen {row["size"]} byte count.'
                            out.write(block)
                            progress.add_bytes(len(block))
            if partial.stat().st_size != row['size']:
                last_error = f'size {partial.stat().st_size} != {row["size"]}'
                time.sleep(2 * attempt)
                continue
            if sha256_of(partial) != row['sha256']:
                partial.unlink()  # corrupt bytes are never kept
                last_error = f'SHA256 mismatch (expected {row["sha256"]})'
                time.sleep(2 * attempt)
                continue
            try:
                os.link(partial, destination)
            except FileExistsError:
                if not is_verified(destination, row):
                    return 'Existing archive differs from the frozen manifest. Move it before retrying.'
            partial.unlink(missing_ok=True)
            return None
        except (urllib.error.URLError, OSError, TimeoutError) as exc:
            last_error = f'{type(exc).__name__}: {exc}'
            time.sleep(min(5 * attempt, 30))
    return last_error


def select(rows, args):
    if args.datasets:
        wanted = set(args.datasets.split(','))
        rows = [r for r in rows if r.get('dataset') in wanted]
    if args.months:
        wanted = set(args.months.split(','))
        rows = [r for r in rows if r.get('date', '')[:7] in wanted]
    if args.smallest:
        rows = sorted(rows, key=lambda r: r['size'])[:args.smallest]
    if args.limit_files:
        rows = rows[:args.limit_files]
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--manifest', type=Path, default=HERE / 'raw_data_manifest.csv')
    parser.add_argument('--raw-root', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--verify-only', action='store_true', help='Hash existing files, download nothing')
    parser.add_argument('--datasets', help='Comma-separated dataset names')
    parser.add_argument('--months', help='Comma-separated YYYY-MM values')
    parser.add_argument('--limit-files', type=int, help='Use only the first N selected rows')
    parser.add_argument('--smallest', type=int, help='Use only the N smallest files')
    parser.add_argument('--quiet', action='store_true')
    args = parser.parse_args(argv)

    if any(count is not None and count < 1 for count in (args.workers, args.limit_files, args.smallest)):
        parser.error('Worker and subset counts must be positive.')

    rows = select(read_manifest(args.manifest), args)
    if not rows:
        parser.error('No archives match the selection')
    root = args.raw_root.resolve()
    for row in rows:
        target = root / row['path']
        if not target.resolve().is_relative_to(root):
            parser.error(f'Archive path escapes the raw root: {target}')
    if not args.verify_only:
        root.mkdir(parents=True, exist_ok=True)
    print(f'[download] {len(rows)} files, {sum(r["size"] for r in rows) / 2**30:.2f} GiB -> {root}', flush=True)

    pending, ready = [], 0
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        checks = list(pool.map(lambda r: is_verified(root / r['path'], r), rows))
    for row, ok in zip(rows, checks):
        if ok:
            ready += 1
        else:
            pending.append(row)
    print(f'[download] already verified: {ready}; to fetch: {len(pending)}', flush=True)
    if args.verify_only or not pending:
        missing = len(pending)
        print(f'[download] {"verify-only: " if args.verify_only else ""}{ready} verified, {missing} missing or wrong')
        return 1 if missing else 0

    progress = Progress(len(pending), sum(r['size'] for r in pending), args.quiet)
    failures = []

    def work(row):
        error = fetch(row, root / row['path'], progress)
        if error:
            failures.append((row['path'], error))
            print(f'[download] FAILED {row["path"]}: {error}', flush=True)
        progress.finish_file()

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        list(pool.map(work, pending))
    if failures:
        print(f'[download] {len(failures)} file(s) failed; rerun the same command to continue', flush=True)
        return 1
    print(f'[download] all {len(rows)} files verified', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
