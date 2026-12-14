"""Scheduler command subset used by the pipeline launcher."""
import argparse
import getpass
import os
from pathlib import Path
import re
import shlex
import socket
import sys
import time

from common import ACTIVE, daemon_active, load_jobs, matches, positive_int, request, task_label


def parser(name):
    result = argparse.ArgumentParser(prog=name, allow_abbrev=False, add_help=False)
    result.add_argument('--help', action='help')
    return result


def submission_options(p):
    p.add_argument('--parsable', action='store_true')
    p.add_argument('-a', '--array')
    p.add_argument('-d', '--dependency')
    p.add_argument('--kill-on-invalid-dep', choices=('yes', 'no'))
    p.add_argument('-c', '--cpus-per-task', type=positive_int)
    p.add_argument('--mem')
    p.add_argument('-t', '--time')
    p.add_argument('-J', '--job-name')
    p.add_argument('-o', '--output')
    p.add_argument('-e', '--error')
    p.add_argument('--export')
    p.add_argument('--wrap')
    p.add_argument('-p', '--partition')
    p.add_argument('-q', '--qos')
    p.add_argument('-A', '--account')
    p.add_argument('-n', '--ntasks', type=int, choices=(1,))


def array_indices(spec):
    if spec is None:
        return [None], 1
    ranges, separator, limit = spec.partition('%')
    indices = set()
    for rule in ranges.split(','):
        match = re.fullmatch(r'(\d+)(?:-(\d+)(?::([1-9]\d*))?)?', rule)
        if not match:
            raise ValueError(f'Invalid array index range: {rule}')
        first, last, step = match.groups()
        end = int(last or first)
        if end < int(first):
            raise ValueError(f'Invalid array index range: {rule}')
        indices.update(range(int(first), end + 1, int(step or 1)))
    return sorted(indices), positive_int(limit) if separator else len(indices)


def memory_mib(value):
    match = re.fullmatch(r'([1-9]\d*)([KMGT]?)', value.upper())
    if not match:
        raise ValueError(f'Invalid memory request: {value}. Use MiB or a K, M, G, or T suffix.')
    amount, unit = match.groups()
    if unit == 'K':
        return (int(amount) + 1023) // 1024
    return int(amount) * {'': 1, 'M': 1, 'G': 1024, 'T': 1024 ** 2}[unit]


def time_seconds(value):
    match = re.fullmatch(r'(?:(\d+)-)?(\d+)(?::(\d+)(?::(\d+))?)?', value)
    if not match:
        raise ValueError(f'Invalid time request: {value}')
    days, first, second, third = match.groups()
    if days or third is not None:
        hours, minutes, seconds = int(first), int(second or 0), int(third or 0)
    elif second is not None:
        hours, minutes, seconds = 0, int(first), int(second)
    else:
        hours, minutes, seconds = 0, int(first), 0
    if seconds >= 60 or ((days or third is not None) and minutes >= 60):
        raise ValueError(f'Invalid time request: {value}')
    return positive_int(86400 * int(days or 0) + 3600 * hours + 60 * minutes + seconds)


def exported(spec):
    tokens = spec.split(',')
    inherited = {key: value for key, value in os.environ.items() if not key.startswith('SLURM_')}
    if tokens in (['NONE'], ['NIL']):
        return {}
    environment = {}
    for token in tokens:
        if token == 'ALL':
            environment.update(inherited)
        else:
            name, separator, value = token.partition('=')
            if not re.fullmatch(r'[A-Za-z_][A-Za-z_0-9]*', name):
                raise ValueError(f'Invalid export name: {name}')
            if name.startswith('SLURM_'):
                continue
            if separator:
                environment[name] = value
            elif name in inherited:
                environment[name] = inherited[name]
    return environment


def submit(state, argv):
    p = parser('sbatch')
    submission_options(p)
    p.add_argument('script', nargs='?')
    p.add_argument('script_args', nargs=argparse.REMAINDER)
    opts = p.parse_args(argv)
    source = None
    if (opts.script is None) == (opts.wrap is None):
        p.error('Give either a script or --wrap')
    if opts.script:
        source = Path(opts.script).read_text()
        directives = []
        for line in source.splitlines():
            line = line.strip()
            if line and not line.startswith('#'):
                break
            if line.startswith(('#SBATCH ', '#SBATCH\t')):
                directives.extend(shlex.split(line[len('#SBATCH'):], comments=True))
        defaults = parser('sbatch script directives')
        submission_options(defaults)
        for key, value in vars(defaults.parse_args(directives)).items():
            if getattr(opts, key) is None:
                setattr(opts, key, value)
    indices, throttle = array_indices(opts.array)
    if opts.dependency and not re.fullmatch(r'afterok:\d+(?:_\d+)?(?::\d+(?:_\d+)?)*', opts.dependency):
        p.error('Expected --dependency=afterok:JOB[:JOB...]')
    dependencies = opts.dependency.split(':')[1:] if opts.dependency else []
    spec = dict(indices=indices, throttle=throttle, dependencies=dependencies,
                kill_invalid=opts.kill_on_invalid_dep == 'yes',
                name=opts.job_name or (Path(opts.script).name if opts.script else 'wrap'),
                cpus=opts.cpus_per_task or 1, memory=memory_mib(opts.mem or '128M'),
                seconds=time_seconds(opts.time or '1-00:00:00'), output=opts.output,
                error=opts.error, environment=exported(opts.export or 'ALL'), cwd=os.getcwd(),
                user=getpass.getuser(), partition=opts.partition or 'local',
                command=opts.script_args if opts.script else ['/bin/sh', '-c', opts.wrap],
                script=source)
    identifier, diagnostic = request(state, 'submit', spec=spec)
    if diagnostic:
        print(diagnostic, file=sys.stderr)
    print(identifier if opts.parsable else f'Submitted batch job {identifier}')


def jobs_query(state, ids=(), user=None, active_only=False):
    try:
        return request(state, 'jobs', ids=list(ids), user=user, active_only=active_only)
    except OSError:
        running = daemon_active(state)
        jobs = load_jobs(state).values()
        for job in jobs:
            if not running:
                for task in job['tasks']:
                    if task['state'] == 'RUNNING':
                        task.update(state='FAILED', reason='DaemonInterrupted', exit_code='1:0')
        return [job for job in jobs if (not user or user == job['user'])
                and any(matches(job, task, ids) for task in job['tasks'])]


def queue_values(job, task):
    reason = task['reason']
    return {'i': task_label(job, task), 'A': job['id'], 'j': job['name'],
            'T': task['state'], 't': {'PENDING': 'PD', 'RUNNING': 'R'}.get(task['state'], task['state']),
            'R': reason, 'r': reason, 'C': job['cpus'], 'P': job['partition'],
            'E': ('afterok:' + ':'.join(task['waiting']) if task.get('waiting') else '(null)')}


def render(fmt, values):
    def field(match):
        name = match[1]
        if name not in values:
            raise ValueError(f'Unsupported output field: %{name}')
        return str(values[name])
    return re.sub(r'%([A-Za-z])', field, fmt)


def squeue(state, argv):
    p = parser('squeue')
    p.add_argument('-h', '--noheader', action='store_true')
    p.add_argument('-j', '--jobs', default='')
    p.add_argument('-u', '--user')
    p.add_argument('-t', '--states', default='PENDING,RUNNING')
    p.add_argument('-o', '--format', default='%i %P %j %T %R')
    p.add_argument('-a', '--all', action='store_true')
    p.add_argument('-r', '--array', action='store_true')
    opts = p.parse_args(argv)
    states = {piece.upper() for piece in opts.states.split(',')}
    states = ACTIVE if 'ALL' in states else states
    ids = set(filter(None, opts.jobs.split(',')))
    if not opts.noheader:
        headers = dict(i='JOBID', A='JOBID', P='PARTITION', j='NAME', T='STATE', t='ST',
                       R='NODELIST(REASON)', r='REASON', C='CPUS', E='DEPENDENCY')
        print(render(opts.format, headers))
    for job in jobs_query(state, ids, opts.user, active_only=True):
        for task in job['tasks']:
            if task['state'] in states and matches(job, task, ids):
                print(render(opts.format, queue_values(job, task)))


def elapsed(task):
    start = task['started']
    duration = max(0, int((task['ended'] or time.time()) - start)) if start else 0
    days, seconds = divmod(duration, 86400)
    hours, seconds = divmod(seconds, 3600)
    minutes, seconds = divmod(seconds, 60)
    return (f'{days}-' if days else '') + f'{hours:02}:{minutes:02}:{seconds:02}'


def sacct(state, argv):
    p = parser('sacct')
    p.add_argument('-j', '--jobs', default='')
    p.add_argument('-n', '--noheader', action='store_true')
    p.add_argument('-P', '--parsable2', action='store_true')
    p.add_argument('-p', '--parsable', action='store_true')
    p.add_argument('-X', '--allocations', action='store_true')
    p.add_argument('-o', '--format', default='JobID,JobName,State,ExitCode')
    opts = p.parse_args(argv)
    headers = [field.strip().split('%', 1)[0] for field in opts.format.split(',')]
    fields = [field.lower() for field in headers]
    supported = {'jobid', 'jobname', 'state', 'exitcode', 'elapsed', 'alloccpus', 'maxrss', 'reason'}
    if unsupported := set(fields) - supported:
        p.error(f'Unsupported accounting fields: {", ".join(sorted(unsupported))}')
    ids = set(filter(None, opts.jobs.split(',')))
    separator = '|' if opts.parsable or opts.parsable2 else ' '
    suffix = '|' if opts.parsable and not opts.parsable2 else ''
    if not opts.noheader:
        print(separator.join(headers) + suffix)
    for job in jobs_query(state, ids):
        for task in job['tasks']:
            if not matches(job, task, ids):
                continue
            values = dict(jobid=task_label(job, task), jobname=job['name'], state=task['state'], reason=task['reason'],
                          exitcode=task['exit_code'], elapsed=elapsed(task), alloccpus=str(job['cpus']),
                          maxrss=f"{task['rss']}K" if task['rss'] is not None else '')
            print(separator.join(values[name] for name in fields) + suffix)


def scancel(state, argv):
    p = parser('scancel')
    p.add_argument('-n', '--name')
    p.add_argument('jobs', nargs='*')
    opts = p.parse_args(argv)
    if not opts.name and not opts.jobs:
        p.error('Give a job ID or --name')
    request(state, 'cancel', ids=opts.jobs, name=opts.name)


def sinfo(state, argv):
    p = parser('sinfo')
    p.add_argument('-h', '--noheader', action='store_true')
    p.add_argument('-o', '--format', default='%P|%C')
    opts = p.parse_args(argv)
    info = request(state, 'info')
    total, _ = info['capacity']
    used = info['used_cpus']
    if not opts.noheader:
        print(render(opts.format, dict(P='PARTITION', C='CPUS(A/I/O/T)')))
    print(render(opts.format, dict(P='local*', C=f'{used}/{total-used}/0/{total}')))


def scontrol(state, argv):
    p = parser('scontrol')
    p.add_argument('--oneliner', '-o', action='store_true')
    p.add_argument('action', choices=('show',))
    p.add_argument('kind', choices=('job',))
    p.add_argument('job')
    opts = p.parse_args(argv)
    for job in jobs_query(state, {opts.job}):
        print(f"JobId={job['id']} ArrayJobId={job['id']} JobName={job['name']} "
              f"ArrayTaskThrottle={job['throttle']}")


if __name__ == '__main__':
    name, *argv = sys.argv[1:]
    try:
        root = Path(os.environ['FIN516_LOCAL_STATE'])
    except KeyError:
        sys.exit(f'{name}: set FIN516_LOCAL_STATE to the local scheduler state directory')
    try:
        commands = dict(sbatch=submit, squeue=squeue, sacct=sacct, scancel=scancel,
                        sinfo=sinfo, scontrol=scontrol)
        commands[name](root, argv)
    except (OSError, ValueError) as error:
        sys.exit(f'{name}: {error}')
