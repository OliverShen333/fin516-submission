"""Select and install the locked wheels for the running CPython interpreter."""
import hashlib
import json
import platform
import sys
from pathlib import Path

LOCK = Path(__file__).with_name('offline_wheels.json')


def interpreter_abi():
    return f'cp{sys.version_info.major}{sys.version_info.minor}'


def wheels(recorded_abi=None):
    profiles = json.loads(LOCK.read_text())
    if recorded_abi:
        return profiles[recorded_abi]
    abi = interpreter_abi()
    libc, version = platform.libc_ver()
    if (abi not in profiles or platform.python_implementation() != 'CPython'
            or getattr(sys, 'abiflags', '') or sys.platform != 'linux'
            or platform.machine() != 'x86_64' or libc != 'glibc'
            or tuple(map(int, version.split('.')[:2])) < (2, 28)):
        raise RuntimeError('Use standard CPython 3.10 through 3.14 on Linux x86-64 with glibc 2.28 or newer.')
    return profiles[abi]


def digest(path):
    sha = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            sha.update(block)
    return sha.hexdigest()


def wheel_matches(path, entry):
    return (not path.is_symlink() and path.is_file()
            and path.stat().st_size == entry['bytes'] and digest(path) == entry['sha256'])


def verify(directory, profile):
    expected = {entry['filename'] for entry in profile.values()}
    actual = {path.name for path in directory.glob('*.whl')}
    if actual != expected:
        raise ValueError(f'Wheelhouse membership differs: missing={sorted(expected-actual)}, extra={sorted(actual-expected)}')
    for entry in profile.values():
        if not wheel_matches(directory / entry['filename'], entry):
            raise ValueError(f'Wheel size or SHA256 mismatch: {entry["filename"]}')


def requirements(profile):
    return ''.join(f'{package}=={entry["version"]} --hash=sha256:{entry["sha256"]}\n'
                   for package, entry in profile.items())
