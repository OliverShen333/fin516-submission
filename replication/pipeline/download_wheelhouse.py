"""Download and verify the full locked wheelhouse outside the checkout."""
import argparse
import fcntl
import json
import os
import shutil
import socket
import tempfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from offline import verify, wheel_matches, wheels

P = Path(__file__).resolve().parents[1]


def download(target, profile):
    target.mkdir(parents=True, exist_ok=True)
    with (target / '.download.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        extras = {p.name for p in target.glob('*.whl')} - {r['filename'] for r in profile.values()}
        if extras:
            raise ValueError(f'Move these wheels out of {target} or use a clean --wheelhouse: {sorted(extras)}')

        def fetch(entry):
            path = target / entry['filename']
            if wheel_matches(path, entry):
                return
            with tempfile.TemporaryDirectory(prefix='.wheel-', dir=target) as directory:
                staging = Path(directory) / path.name
                with urllib.request.urlopen(entry['url'], timeout=60) as response, staging.open('wb') as out:
                    shutil.copyfileobj(response, out, 1 << 20)
                if not wheel_matches(staging, entry):
                    raise ValueError(f'Download does not match locked size or SHA256: {path.name}')
                staging.replace(path)

        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(fetch, profile.values()))
        verify(target, profile)
    print(f'Verified {len(profile)} offline wheels')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--wheelhouse', type=Path, default=os.environ.get('FIN516_WHEELHOUSE'))
    parser.add_argument('--dns-overrides', type=Path,
                        help='Optional host/IP map preserving TLS verification')
    args = parser.parse_args()
    if args.wheelhouse is None:
        parser.error('--wheelhouse or FIN516_WHEELHOUSE must name the target directory')
    target = args.wheelhouse.resolve()
    if target.is_relative_to(P.parent) or P.parent.is_relative_to(target):
        parser.error('Wheel data must be outside the source checkout')
    if args.dns_overrides:
        mapping = json.loads(args.dns_overrides.read_text())
        original = socket.getaddrinfo

        def resolve(host, *args, **kwargs):
            return original(mapping.get(host, host), *args, **kwargs)

        socket.getaddrinfo = resolve
    try:
        download(target, wheels())
    except (OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f'{exc}\n')


if __name__ == '__main__':
    main()
