"""Compute incremental allocation budgets by filesystem and user quota."""
import shutil
import subprocess
from pathlib import Path

GIB = 1 << 30


def existing_ancestor(path):
    return next(p for p in (path, *path.parents) if p.exists())


def quota_limits():
    if not shutil.which('quota'):
        return {}
    try:
        result = subprocess.run(['quota', '-p', '-w'], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return {}
    # quota can exit nonzero when a reported filesystem is already over quota.
    limits = {}
    for line in result.stdout.splitlines():
        fields = line.split()
        if len(fields) < 4:
            continue
        try:
            used, soft, hard = (int(field.rstrip('*')) for field in fields[1:4])
        except ValueError:
            continue
        active = [limit for limit in (soft, hard) if limit]
        if active:
            limits[fields[0]] = max(0, min(active) - used) * 1024 / GIB
    return limits


def free_gib(path, quotas):
    probe = existing_ancestor(path)
    free = shutil.disk_usage(probe).free / GIB
    if quotas and shutil.which('findmnt'):
        try:
            result = subprocess.run(['findmnt', '-n', '-o', 'SOURCE,TARGET', '-T', str(probe)],
                                    capture_output=True, text=True, timeout=10)
            if not result.returncode:
                keys = result.stdout.strip().split(maxsplit=1)
                for key in keys:
                    if key in quotas:
                        return min(free, quotas[key]), f'filesystem space and user quota ({key})'
        except (OSError, subprocess.TimeoutExpired):
            pass
    return free, 'filesystem space; user quota unavailable'


def budgets(requirements):
    groups = {}
    for path, gib in requirements:
        device = existing_ancestor(path).stat().st_dev
        groups.setdefault(device, []).append((path, gib))
    quotas = quota_limits()
    for group in groups.values():
        free, source = min(free_gib(path, quotas) for path, _ in group)
        yield [path for path, _ in group], sum(gib for _, gib in group), free, source


def missing_raw_bytes(root, row):
    final = root / row['path']
    if final.is_file() and final.stat().st_size == row['size']:
        return 0
    partial = final.with_name(final.name + '.part')
    if not partial.is_symlink() and partial.is_file() and partial.stat().st_size <= row['size']:
        return row['size'] - partial.stat().st_size
    return row['size']
