"""Verify the full offline wheelhouse for the running CPython interpreter."""
import argparse
import os
from pathlib import Path

from offline import verify, wheels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--wheelhouse', type=Path, default=os.environ.get('FIN516_WHEELHOUSE'))
    args = parser.parse_args()
    if args.wheelhouse is None:
        parser.error('--wheelhouse or FIN516_WHEELHOUSE must name the downloaded wheel directory')
    try:
        profile = wheels()
        verify(args.wheelhouse, profile)
    except (OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f'{exc}\n')
    print(f'Verified {len(profile)} offline wheels')


if __name__ == '__main__':
    main()
