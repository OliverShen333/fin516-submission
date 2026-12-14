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


def machine_limits(proc_root=Path('/proc'), cgroup_root=None):
    if hasattr(os, 'sched_getaffinity'):
        cpus, cpu_source = len(os.sched_getaffinity(0)), 'CPU affinity'
    else:
        cpus, cpu_source = os.cpu_count() or 1, 'logical CPU count'
    if sys.platform == 'darwin':
        ram = int(subprocess.check_output(['sysctl', '-n', 'hw.memsize']))
    else:
        ram = os.sysconf('SC_PHYS_PAGES') * os.sysconf('SC_PAGE_SIZE')
    memory_limits, cpu_limits = cgroups.limits(proc_root, cgroup_root) if sys.platform == 'linux' else ([], [])
    return min([(cpus, cpu_source), *cpu_limits]), min([(ram, 'physical RAM'), *memory_limits])


def machine_capacity(proc_root=Path('/proc'), cgroup_root=None):
    (cpus, _), (ram, _) = machine_limits(proc_root, cgroup_root)
    # Requests use whole CPUs. A fractional allocation still runs one task.
    return max(1, int(cpus)), ram // MIB


def machine_description():
    (cpus, cpu_source), (ram, ram_source) = machine_limits()
    return f'{cpus:g} CPUs ({cpu_source}), {ram / 2**30:.2f} GiB RAM ({ram_source})'


def capacity(cpus=None, mem=None):
    detected_cpus, detected_mem = machine_capacity()
    return (cpus or positive_int(os.environ.get('FIN516_LOCAL_CPUS', detected_cpus)),
            mem or (memory_budget(os.environ['FIN516_LOCAL_MEM_GIB'])
                    if 'FIN516_LOCAL_MEM_GIB' in os.environ else detected_mem * 9 // 10))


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
