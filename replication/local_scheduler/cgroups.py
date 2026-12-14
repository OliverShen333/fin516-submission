"""Linux cgroup limits for the current process and its ancestors."""
from pathlib import Path
import re


def read(path):
    try:
        return path.read_text().strip()
    except OSError:
        return ''


def unescape(text):
    return re.sub(r'\\([0-7]{3})', lambda match: chr(int(match[1], 8)), text)


def mounts(proc_root):
    for row in read(proc_root/'self/mountinfo').splitlines():
        before, sep, after = row.partition(' - ')
        fields, filesystem = before.split(), after.split()
        if sep and len(fields) >= 5 and len(filesystem) >= 3 and filesystem[0] in ('cgroup', 'cgroup2'):
            yield (filesystem[0], Path(unescape(fields[3])), Path(unescape(fields[4])),
                   set(filesystem[2].split(',')))


def hierarchy(mount, root, membership):
    if '..' in membership.parts:
        return
    if membership.is_relative_to(root):
        relative = membership.relative_to(root)
    else:
        # A cgroup namespace can report membership relative to the mounted subtree.
        relative = membership.relative_to('/')
    current = mount/relative
    while True:
        yield current
        if current == mount:
            break
        current = current.parent


def finite_limit(text, minimum=1):
    try:
        number = int(text)
    except ValueError:
        return None
    # Linux v1 uses a page-rounded LONG_MAX for unlimited memory.
    return number if minimum <= number < 2**60 else None


def limits(proc_root=Path('/proc'), cgroup_root=None):
    """Return (memory, CPU) candidates with their limit-file paths."""
    memory, cpus = [], []
    mounted = list(mounts(proc_root)) if cgroup_root is None else []
    for line in read(proc_root/'self/cgroup').splitlines():
        parts = line.split(':', 2)
        if len(parts) != 3 or not parts[2].startswith('/'):
            continue
        _, group, path = parts
        membership = Path(path)
        controllers = set(group.split(',')) & {'memory', 'cpu'}
        if not group:
            candidates = ([(cgroup_root, Path('/'))] if cgroup_root is not None else
                          [(mount, root) for kind, root, mount, _ in mounted if kind == 'cgroup2'])
            for mount, root in candidates:
                for directory in hierarchy(mount, root, membership):
                    collect(directory, memory, cpus, unified=True)
        for controller in sorted(controllers):
            if cgroup_root is None:
                candidates = [(mount, root) for kind, root, mount, options in mounted
                              if kind == 'cgroup' and controller in options]
            else:
                candidates = [(cgroup_root/name, Path('/')) for name in sorted({group, controller})]
            for mount, root in candidates:
                for directory in hierarchy(mount, root, membership):
                    collect(directory, memory if controller == 'memory' else None,
                            cpus if controller == 'cpu' else None, unified=False)
    return memory, cpus


def collect(directory, memory, cpus, unified):
    if memory is not None:
        path = directory/('memory.max' if unified else 'memory.limit_in_bytes')
        limit = finite_limit(read(path), minimum=0)
        if limit is not None:
            memory.append((limit, str(path)))
    if cpus is not None:
        path = directory/('cpu.max' if unified else 'cpu.cfs_quota_us')
        if unified:
            fields = read(path).split()
            quota, period = fields if len(fields) == 2 else ('', '')
        else:
            quota, period = read(path), read(directory/'cpu.cfs_period_us')
        quota, period = finite_limit(quota), finite_limit(period)
        if quota is not None and period is not None:
            cpus.append((quota / period, str(path)))


def current_usage(limit_path):
    """Bytes in use by the cgroup that owns a memory limit file, or None when the usage is unreadable or malformed."""
    path = Path(limit_path)
    name = 'memory.current' if path.name == 'memory.max' else 'memory.usage_in_bytes'
    try:
        return max(0, int(read(path.with_name(name))))
    except ValueError:
        return None
