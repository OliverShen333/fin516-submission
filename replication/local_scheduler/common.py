"""Local scheduler capacity, state files, and socket protocol."""
import fcntl
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import tempfile
import time
from decimal import Decimal, InvalidOperation
try:
    from . import cgroups
except ImportError:
    import cgroups

DIRECTORY = '.local-scheduler'
MIB = 2 ** 20
ACTIVE = {'PENDING', 'RUNNING'}


def positive_int(value):
    number = int(value)
    if number < 1:
        raise ValueError('Expected a positive integer')
    return number


def memory_budget(value):
    try:
        number = Decimal(value)
        if not number.is_finite() or number * 1024 < 1:
            raise ValueError
        return int(number * 1024)
    except (InvalidOperation, ValueError) as error:
        raise ValueError('Expected a memory budget of at least 1 MiB, in GiB') from error


def physical_ram():
    if sys.platform == 'darwin':
        return int(subprocess.check_output(['sysctl', '-n', 'hw.memsize']))
    return os.sysconf('SC_PHYS_PAGES') * os.sysconf('SC_PAGE_SIZE')


def machine_limits(proc_root=Path('/proc'), cgroup_root=None):
    if hasattr(os, 'sched_getaffinity'):
        cpus, cpu_source = len(os.sched_getaffinity(0)), 'CPU affinity'
    else:
        cpus, cpu_source = os.cpu_count() or 1, 'logical CPU count'
    ram = physical_ram()
    memory_limits, cpu_limits = cgroups.limits(proc_root, cgroup_root) if sys.platform == 'linux' else ([], [])
    return min([(cpus, cpu_source), *cpu_limits]), min([(ram, 'physical RAM'), *memory_limits])


def available_memory(proc_root=Path('/proc')):
    """Bytes the kernel reports as available, or None."""
    for row in cgroups.read(proc_root/'meminfo').splitlines():
        fields = row.split()
        if len(fields) >= 2 and fields[0] == 'MemAvailable:' and fields[1].isdigit():
            return int(fields[1]) * 1024
    return None


def memory_state(proc_root=Path('/proc'), cgroup_root=None):
    """Hard limit, current usage and default budget of memory, in bytes.

    The remaining memory is the smallest of the host MemAvailable and, for every nested
    cgroup level, the limit minus the current usage. A level whose usage cannot be read
    counts as fully used: its remaining memory is the smaller of its limit and the host
    MemAvailable. The budget is 90% of the remaining memory.
    """
    ram, ram_source = physical_ram(), 'physical RAM'
    free = available_memory(proc_root)
    free = ram if free is None else min(ram, free)
    levels = [(free, ram, ram - free, ram_source)]
    if sys.platform == 'linux':
        for value, path in cgroups.limits(proc_root, cgroup_root)[0]:
            if value > ram:
                continue
            usage = cgroups.current_usage(path)
            remaining = min(value, free) if usage is None else value - usage
            levels.append((remaining, value, value - remaining if usage is None else usage, path))
    remaining, limit, current, source = min(levels)
    return dict(limit=limit, source=source, current=current, remaining=max(0, remaining),
                budget=max(0, remaining) * 9 // 10)


def machine_capacity(proc_root=Path('/proc'), cgroup_root=None):
    (cpus, _), (ram, _) = machine_limits(proc_root, cgroup_root)
    # Requests use whole CPUs. A fractional allocation still runs one task.
    return max(1, int(cpus)), ram // MIB


def machine_description(proc_root=Path('/proc'), cgroup_root=None):
    (cpus, cpu_source), _ = machine_limits(proc_root, cgroup_root)
    memory = memory_state(proc_root, cgroup_root)
    return (f'{cpus:g} CPUs ({cpu_source}); memory limit {memory["limit"] / 2**30:.2f} GiB ({memory["source"]}), '
            f'in use {memory["current"] / 2**30:.2f} GiB, default budget {memory["budget"] / 2**30:.2f} GiB')


def capacity(cpus=None, mem=None, allow_overcommit=False):
    """Return the (CPUs, MiB) budget; a request above the detected hard limit is refused."""
    detected_cpus, detected_mem = machine_capacity()
    cpus = cpus or positive_int(os.environ.get('FIN516_LOCAL_CPUS', detected_cpus))
    explicit = bool(mem) or 'FIN516_LOCAL_MEM_GIB' in os.environ
    mem = mem or (memory_budget(os.environ['FIN516_LOCAL_MEM_GIB'])
                  if 'FIN516_LOCAL_MEM_GIB' in os.environ else memory_state()['budget'] // MIB)
    if not allow_overcommit:
        for name, asked, limit, unit in (('CPUs', cpus, detected_cpus, ''), ('memory', mem, detected_mem, ' MiB')):
            if asked > limit:
                raise ValueError(f'Requested {name} budget {asked}{unit} exceeds the detected limit {limit}{unit}. '
                                 'Lower it or pass --allow-overcommit.')
    if explicit and mem <= detected_mem:
        remaining = memory_state()['remaining'] // MIB
        if mem > remaining:
            print(f'Warning: requested memory budget {mem} MiB is above the {remaining} MiB remaining now '
                  f'(hard limit {detected_mem} MiB); continuing.', file=sys.stderr)
    return cpus, mem


def enforce_memory():
    return os.environ.get('FIN516_LOCAL_ENFORCE_MEMORY') == '1'


def write_json(path, value):
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(value, stream, separators=(',', ':'))
            stream.flush()
            os.fsync(stream.fileno())
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def load_jobs(state):
    files = sorted(state.glob('[0-9]*.json'), key=lambda path: int(path.stem))
    return {int(path.stem): json.loads(path.read_text()) for path in files}


def request(state, op, **values):
    endpoint = json.loads((state / 'endpoint.json').read_text())
    if endpoint['host'] != socket.gethostname():
        raise ConnectionError(f"Local scheduler was started on {endpoint['host']}")
    with socket.socket(socket.AF_UNIX) as client:
        client.settimeout(10)
        client.connect(endpoint['socket'])
        client.sendall(json.dumps(dict(op=op, **values)).encode() + b'\n')
        response = client.makefile('rb')
        with response:
            line = response.readline()
        if not line:
            raise ConnectionError('Local scheduler closed the connection')
        result = json.loads(line)
    if 'error' in result:
        raise ValueError(result['error'])
    return result['value']


def daemon_active(state):
    try:
        with (state / 'daemon.lock').open() as lock:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except FileNotFoundError:
        return False
    except BlockingIOError:
        return True
    return False


def ensure_daemon(state, cpus, memory):
    state.mkdir(parents=True, exist_ok=True, mode=0o700)
    service = Path(__file__).with_name('service.py')
    budget = [cpus, memory]
    child = None
    log = state / 'daemon.log'
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        try:
            info = request(state, 'info')
        except OSError:
            if not daemon_active(state) and child is None:
                with log.open('ab') as stream:
                    child = subprocess.Popen([sys.executable, '-B', str(service), str(state),
                                              '--cpus', str(cpus), '--memory', str(memory)],
                                             stdin=subprocess.DEVNULL, stdout=stream,
                                             stderr=subprocess.STDOUT, start_new_session=True)
            if child is not None and child.poll() not in (None, 0):
                break
            time.sleep(.10)
            continue
        if info['capacity'] != budget or info.get('enforce_memory', False) != enforce_memory():
            raise ValueError('Local scheduler already has different resource settings. '
                             'Stop it with --local --stop before changing them.')
        return
    raise ValueError(f'Local scheduler could not start on this machine. See {log}.')


def stop_daemon(state):
    if not daemon_active(state):
        return False
    request(state, 'stop')
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        if not daemon_active(state):
            return True
        time.sleep(.10)
    raise ValueError('Local scheduler did not stop')


def output_path(job, task, key):
    names = {'%': '%', 'A': job['id'], 'a': task['index'] if task['index'] is not None else 4294967294,
             'j': task['id'], 'x': job['name']}
    pattern = job[key] or job['output'] or (
        'slurm-%A_%a.out' if task['index'] is not None else 'slurm-%j.out')
    name = re.sub(r'%([%Aajx])', lambda match: str(names[match[1]]), pattern)
    return Path(job['cwd']) / name


def task_label(job, task):
    return str(job['id']) if task['index'] is None else f"{job['id']}_{task['index']}"


def matches(job, task, ids):
    return (not ids or str(job['id']) in ids or str(task['id']) in ids
            or task_label(job, task) in ids)
