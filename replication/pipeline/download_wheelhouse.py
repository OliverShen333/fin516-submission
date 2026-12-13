"""Download exact official CPU wheels into an external directory and verify hashes."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

P = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--wheelhouse', type=Path, default=os.environ.get('FIN516_WHEELHOUSE'),
                        help='Target directory (default: FIN516_WHEELHOUSE); must lie outside the checkout')
    parser.add_argument('--dns-overrides', type=Path,
                        help='Optional host/IP map; preserves original TLS/SNI verification')
    args = parser.parse_args()
    if args.wheelhouse is None:
        parser.error('--wheelhouse or FIN516_WHEELHOUSE must name the target directory')
    target = args.wheelhouse.resolve()
    if target.is_relative_to(P.parent):
        parser.error('Wheel data must be outside the source checkout')
    target.mkdir(parents=True, exist_ok=True)
    pip = [sys.executable, '-m', 'pip']
    if args.dns_overrides:
        mapping = json.loads(args.dns_overrides.read_text())
        wrapper = ("import socket,sys,runpy,json; original=socket.getaddrinfo; "
                   "mapping=json.loads(sys.argv.pop(1)); "
                   "socket.getaddrinfo=lambda host,*a,**k: original(mapping.get(host,host),*a,**k); "
                   "sys.argv[0]='pip'; runpy.run_module('pip',run_name='__main__')")
        pip = [sys.executable, '-c', wrapper, json.dumps(mapping)]
    subprocess.run(pip + ['download', '--no-cache-dir',
                    '--only-binary=:all:', '--no-deps', '--require-hashes',
                    '--index-url', 'https://download.pytorch.org/whl/cpu',
                    '--dest', str(target), '-r', str(P/'wheelhouse.lock')], check=True)
    subprocess.run([sys.executable, str(P/'pipeline/verify_wheelhouse.py'),
                    '--wheelhouse', str(target)], check=True)


if __name__ == '__main__':
    main()
