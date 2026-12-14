#!/usr/bin/env python3
"""One command from a blank environment to the whole paper.

Run through run_all.sh:

    bash replication/run_all.sh --workdir /path/to/large/disk/fin516

Steps, in order:
  preflight   Slurm, modules, Python, network, free space
  environment pinned Python dependencies in a shared venv (login node)
  data        every file of raw_data_manifest.csv, resumable and hash-verified
  pipeline    read-only release copy, then the Slurm launcher (all stages through the paper PDF)
  finish      wait for the jobs, print where the PDF, ledger, tables and comparison are

Everything lives under one work directory:
  raw/  venv/  release/<id>/  run/  logs/  output/  run_all_state.json

The same command resumes a run and reuses verified inputs and completed work.
"""
import argparse
import fcntl
import hashlib
import json
import os
import pwd
import re
import shutil
import tempfile
import socket
import stat
import subprocess
import sys
import time
import urllib.request
from download_raw import read_manifest as load_manifest, sha256_of as file_digest
from local_scheduler.common import (DIRECTORY as LOCAL_SCHEDULER_DIR, capacity, daemon_active,
                                    enforce_memory, ensure_daemon, machine_description, memory_budget,
                                    positive_int, request as scheduler_request, stop_daemon)
from pipeline.environment_smoke import paper_toolchain
from pipeline.storage_preflight import budgets, missing_raw_bytes
from pipeline.writable_copy import copytree_writable, make_writable
from pathlib import Path

HERE = Path(__file__).resolve().parent          # replication/
REPO = HERE.parent                              # repository root
STEPS = ['preflight', 'environment', 'data', 'pipeline', 'finish']
REQUIREMENTS = HERE / 'requirements.txt'
GIB = 2 ** 30
PIPELINE_ENTRY = Path('replication/pipeline/run.py')


def env(name, default=''):
    return os.environ.get(name, default)


def say(text=''):
    print(text, flush=True)


def plan(args, text):
    say(('[plan] ' if args.dry_run else '[run]  ') + text)


# ----------------------------------------------------------------------------- arguments

def parse(argv):
    p = argparse.ArgumentParser(
        allow_abbrev=False,
        description='Blank environment to the whole paper: wheels, raw data, Slurm pipeline, PDF.',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='Arguments after "--" go to replication/pipeline/run.py unchanged.\n\n'
               'Exit status:\n'
               '  0  the run succeeded, no comparison cell lies outside its class tolerance and the\n'
               '     paper-precision verdict is PASS\n'
               '  1  a pipeline or execution failure\n'
               '  2  the run completed and the PDF was published, but a cell lies outside its class\n'
               '     tolerance or the paper-precision verdict is FAIL')
    p.add_argument('--workdir', type=Path, default=env('FIN516_WORKDIR') or None,
                   help='Single directory for everything (or set FIN516_WORKDIR)')
    p.add_argument('--config', help='Read settings from this shell file (run_all.sh)')
    p.add_argument('--raw-root', type=Path,
                   help='Raw archive root, default <workdir>/raw (holds binance/...)')
    p.add_argument('--run-root', type=Path,
                   help='Pipeline run root, default <workdir>/run')
    p.add_argument('--dry-run', action='store_true', help='Print every step and change nothing')
    p.add_argument('--download-only', action='store_true', help='Download and verify raw data only')
    p.add_argument('--skip-download', action='store_true', help='Do not download; the files must already verify')
    p.add_argument('--detach', action='store_true', help='Run in the background with a log file; you may log out')
    p.add_argument('--status', action='store_true', help='Show progress and exit')
    p.add_argument('--local', action='store_true', help='Run the pipeline on this machine without Slurm')
    p.add_argument('--local-cpus', type=positive_int, metavar='N', help='CPU budget for the local scheduler')
    p.add_argument('--local-mem-gib', type=memory_budget, metavar='N', help='Memory budget in GiB for the local scheduler')
    p.add_argument('--allow-overcommit', action='store_true',
                   help='Accept --local-cpus or --local-mem-gib above the detected machine or cgroup limit')
    p.add_argument('--stop', action='store_true', help='Stop the scheduler for a local run')
    p.add_argument('--from-stage', choices=STEPS, default='preflight',
                   help='Skip preparation steps before this one after preflight: ' + ', '.join(STEPS))
    p.add_argument('--to-stage', choices=STEPS, default='finish',
                   help='Stop after this step (default: finish)')
    p.add_argument('--prune', action='store_true',
                   help='After the final comparison delete receipt-verified generated data. The run can no longer be resumed.')
    p.add_argument('--no-wait', action='store_true', help='Return after submitting; do not wait for the jobs')
    p.add_argument('--poll-seconds', type=int, default=int(env('FIN516_POLL_SECONDS', '120')))
    p.add_argument('--skip-space-check', action='store_true')
    p.add_argument('--skip-network-check', action='store_true')
    t = p.add_argument_group('test switches (data step only; the pipeline is not started)')
    t.add_argument('--limit-files', type=int, help='Use the first N manifest files')
    t.add_argument('--smallest', type=int, help='Use the N smallest manifest files')
    t.add_argument('--months', help='Comma-separated YYYY-MM list')
    t.add_argument('--datasets', help='Comma-separated dataset names')
    p.add_argument('launcher_args', nargs='*', help=argparse.SUPPRESS)
    argv = list(argv)
    extra = []
    if '--' in argv:
        i = argv.index('--')
        argv, extra = argv[:i], argv[i + 1:]
    args = p.parse_args(argv)
    if any(option.split('=', 1)[0] in {'--run-root', '--raw-root', '--resume', '--dry-run'} for option in extra):
        p.error('Set run and raw roots, resume and dry run through run_all.sh')
    args.launcher_args = extra
    if args.workdir is None:
        p.error('give --workdir DIR or set FIN516_WORKDIR')
    args.workdir = args.workdir.expanduser().resolve()
    w = args.workdir
    state = load_state(args) if args.status or args.stop else {}
    if args.status and state.get('local'):
        args.local = True
    if not args.local and (args.stop or args.allow_overcommit or args.local_cpus is not None
                           or args.local_mem_gib is not None):
        p.error('--stop, --local-cpus, --local-mem-gib and --allow-overcommit require --local')
    for attr, variable, default in (('raw_root', 'FIN516_RAW_DIR', 'raw'),
                                    ('run_root', 'FIN516_RUN_ROOT', 'run')):
        value = getattr(args, attr) or state.get(attr) or env(variable) or w / default
        setattr(args, attr, Path(value).expanduser().resolve())
    roots = [args.raw_root, args.run_root]
    protected = [w / name for name in ('release', 'logs', 'output', 'state', 'venv')]
    overlaps = lambda a, b: a.is_relative_to(b) or b.is_relative_to(a)
    if any(overlaps(path, REPO) for path in [w, *roots]):
        p.error('Put all work directories outside the checkout and its parent roots')
    if (any(w.is_relative_to(path) or any(overlaps(path, reserved.resolve()) for reserved in protected)
            for path in roots) or any(overlaps(a, b) for i, a in enumerate(roots) for b in roots[i+1:])):
        p.error('Raw and run directories must be distinct and separate from work and release files')
    if args.poll_seconds < 1:
        p.error('--poll-seconds must be positive')
    if STEPS.index(args.from_stage) > STEPS.index(args.to_stage):
        p.error('--from-stage must precede or equal --to-stage')
    if any(value is not None and value < 1 for value in (args.limit_files, args.smallest)):
        p.error('--limit-files and --smallest must be positive')
    rows = read_manifest()
    for value, key in ((args.datasets, 'dataset'), (args.months, 'date')):
        if value is not None and set(value.split(',')) - {r[key][:7] if key == 'date' else r[key] for r in rows}:
            p.error(f'Invalid {key} selection: {value!r}')
    args.subset = any(value is not None for value in (args.limit_files, args.smallest, args.datasets, args.months))
    if args.subset:
        args.download_only = True
        if STEPS.index(args.from_stage) > STEPS.index('data'):
            p.error('Subset switches require the data step')
    if args.subset and not selected_rows(args):
        p.error('No archives match the selection')
    return args


def settings():
    return dict(
        module=env('FIN516_PYTHON_MODULE'),
        partition=env('FIN516_PARTITION'), qos=env('FIN516_QOS'), account=env('FIN516_ACCOUNT'),
        max_array_tasks=env('FIN516_MAX_ARRAY_TASKS', '32'), max_running=env('FIN516_MAX_RUNNING', '8'),
        workers=env('FIN516_DOWNLOAD_WORKERS', '8'),
        need_raw=float(env('FIN516_NEED_RAW_GIB', '96')), need_run=float(env('FIN516_NEED_RUN_GIB', '170')),
        concurrent_jobs=env('FIN516_MAX_CONCURRENT_JOBS', '32'),
        concurrent_cpus=env('FIN516_MAX_CONCURRENT_CPUS', '80'),
        submit_wait=env('FIN516_SUBMIT_LIMIT_WAIT_SECONDS', '600'),
    )


# ----------------------------------------------------------------------------- helpers

def read_manifest():
    return load_manifest(HERE / 'raw_data_manifest.csv')


def selected_rows(args):
    rows = read_manifest()
    if args.months:
        months = set(args.months.split(','))
        rows = [row for row in rows if row['date'][:7] in months]
    if args.datasets:
        datasets = set(args.datasets.split(','))
        rows = [row for row in rows if row['dataset'] in datasets]
    if args.smallest:
        rows = sorted(rows, key=lambda row: row['size'])[:args.smallest]
    return rows[:args.limit_files]


def run(cmd, **kw):
    return subprocess.run(cmd, text=True, **kw)


def venv_python(args):
    return args.workdir/'venv/bin/python'


def environment_ready(args):
    stamp = args.workdir/'venv/.requirements-sha256'
    return (not (args.workdir/'venv').is_symlink() and stamp.is_file()
            and stamp.read_text().strip() == file_digest(REQUIREMENTS)
            and os.access(venv_python(args), os.X_OK))


def present_counts(raw, rows):
    """Cheap check (existence and size only) used by dry run and status."""
    ok = sum(1 for r in rows if (raw / r['path']).is_file() and (raw / r['path']).stat().st_size == r['size'])
    return ok, len(rows)


def tree_digest(root):
    """Digest of relative paths and contents of a source tree (git data and caches excluded)."""
    h = hashlib.sha256()
    for path in sorted(root.rglob('*')):
        rel = path.relative_to(root)
        if '.git' in rel.parts or '__pycache__' in rel.parts or (path.is_dir() and not path.is_symlink()):
            continue
        h.update(str(rel).encode() + b'\0')
        if path.is_symlink():
            h.update(b'L' + os.readlink(path).encode())
        else:
            h.update(b'X' if path.stat().st_mode & 0o111 else b'F')
            with open(path, 'rb') as handle:
                for block in iter(lambda: handle.read(1 << 20), b''):
                    h.update(block)
        h.update(b'\0')
    return h.hexdigest()


def make_read_only(root):
    for current, dirs, files in os.walk(root):
        for name in files:
            f = Path(current) / name
            if not f.is_symlink():
                f.chmod(f.stat().st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
    for current, dirs, files in os.walk(root, topdown=False):
        d = Path(current)
        d.chmod(d.stat().st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))


def ignore_copy(directory, names):
    return [n for n in names if n in ('.git', '__pycache__')]


def state_file(args):
    return args.workdir / 'run_all_state.json'


def load_state(args):
    try:
        return json.loads(state_file(args).read_text())
    except (OSError, ValueError):
        return {}


def save_state(args, state):
    args.workdir.mkdir(parents=True, exist_ok=True)
    tmp = state_file(args).with_suffix('.tmp')
    tmp.write_text(json.dumps(state, indent=2, sort_keys=True) + '\n')
    tmp.replace(state_file(args))


# ----------------------------------------------------------------------------- step 0

def preflight(args, cfg, todo, nodes):
    say('== Step 0: preflight')
    problems = []
    stages = {node['node'].split('.')[0] for node in nodes}
    checks_only = todo == ['preflight']
    needs_pipeline = 'pipeline' in todo or checks_only
    needs_environment = 'environment' in todo or bool(stages - {'init'}) or checks_only
    needs_data = 'data' in todo or 'R' in stages or checks_only
    tools = ('sbatch', 'squeue', 'sacct') if not args.local and (needs_pipeline or 'finish' in todo) else ()
    for tool in tools:
        path = shutil.which(tool)
        say(f'  slurm {tool}: {path or "MISSING"}')
        if not path:
            problems.append(f'Slurm command "{tool}" is required.')
    if args.local:
        cpus, mem = args.local_capacity
        say(f'  detected limits: {machine_description()}')
        say(f'  local scheduler budget: {cpus} CPUs, {mem / 1024:.2f} GiB RAM')
        say(f'  local scheduler memory enforcement: {"on" if enforce_memory() else "off"}')
        if mem < 64 * 1024:
            say('  WARNING: the largest pipeline task requests 64 GiB. '
                'That task will fail unless the local scheduler has a budget of at least 64 GiB.')
        if checks_only or stages & {'environment', 'PDF'}:
            try:
                for program, version in paper_toolchain().items():
                    say(f'  {program}: {version}')
            except (RuntimeError, OSError, subprocess.SubprocessError) as exc:
                problems.append(str(exc))
    if needs_pipeline or needs_environment or args.local:
        say(f'  Python: {sys.executable} {sys.version.split()[0]}; module: {cfg["module"] or "none"}')
        if sys.version_info[:2] < (3, 13):
            problems.append('Use Python 3.13 or newer. The pinned package builds were tested on Python 3.13.')
        if needs_environment and not environment_ready(args):
            try:
                import ensurepip
                say(f'  venv bootstrap: pip {ensurepip.version()}')
            except ImportError as exc:
                problems.append(f'Python must provide venv and ensurepip: {exc}')
    rows = selected_rows(args)
    have, total = present_counts(args.raw_root, rows)
    missing_raw = sum(missing_raw_bytes(args.raw_root, row) for row in rows) / GIB
    say(f'  raw files present: {have}/{total}; still to download: {missing_raw:.2f} GiB')
    urls = {}
    if not args.skip_download:
        if ('data' in todo or (args.local and checks_only)) and missing_raw:
            urls['data.binance.vision'] = next(row['url'] for row in rows
                                               if missing_raw_bytes(args.raw_root, row))
        if ('environment' in todo or (args.local and checks_only)) and not environment_ready(args):
            urls['pypi.org'] = 'https://pypi.org/simple/numpy/'
            urls['download.pytorch.org'] = 'https://download.pytorch.org/whl/cpu/torch/'
    if not (args.dry_run or args.skip_network_check):
        for host, url in urls.items():
            try:
                request = urllib.request.Request(url, method='HEAD')
                with urllib.request.urlopen(request, timeout=20) as response:
                    say(f'  network {host}: HTTP {response.status}')
            except OSError as exc:
                problems.append(f'Unable to reach {host} from the download host: {exc}')
    elif urls:
        say('  network: probes skipped')
    requirements = [(args.workdir, 1.0 if needs_pipeline else 0.01)]
    if needs_data:
        requirements.append((args.raw_root, missing_raw if ('data' in todo or checks_only) and not args.skip_download else 0))
    if needs_environment:
        requirements.append((args.workdir/'venv', 0 if environment_ready(args) else 3))
    if needs_pipeline:
        # Keep the full peak budget on resume. Leftovers moved aside still use space.
        requirements.append((args.run_root, min(cfg['need_run'], 3) if stages and stages <= {'init', 'environment'} else cfg['need_run']))
        temporary = env('FIN516_TMP_DIR')
        if temporary:
            requirements.append((Path(temporary).expanduser().resolve(), 0))
    for roots, needed, free, source in budgets(requirements):
        locations = ', '.join(map(str, roots))
        say(f'  free space: {free:.2f} GiB ({source}); needed: {needed:.2f} GiB for {locations}')
        if needed > free and not args.skip_space_check:
            problems.append(f'Insufficient space for {locations}: need {needed:.2f} GiB, available {free:.2f} GiB.')
    for problem in problems:
        say(f'  PROBLEM: {problem}')
    if problems and not args.dry_run:
        raise SystemExit('Preflight failed.')
    if not problems:
        say('  preflight ok')


# ----------------------------------------------------------------------------- step 1

def environment_step(args, install):
    say('== Step 1: shared Python environment')
    root = args.workdir/'venv'
    python = str(venv_python(args))
    if args.dry_run:
        host = 'this machine' if args.local else 'the login node'
        plan(args, f'prepare or verify {root} from requirements.txt on {host}')
        return
    if environment_ready(args):
        smoke = HERE/'pipeline/environment_smoke.py'
        if run([python, str(smoke), '--versions-only']).returncode:
            raise SystemExit('The shared environment changed. Use a new work directory.')
        say(f'  pinned environment verified: {root}')
        return
    if root.is_symlink() or (args.run_root/'work/job_index.json').exists():
        raise SystemExit(f'The shared environment {root} changed. Use a new work directory.')
    if not install:
        raise SystemExit('Create the environment first with --from-stage environment --to-stage environment.')
    start = time.monotonic()
    say(f'  install pinned requirements into {root}')
    with tempfile.TemporaryDirectory(prefix='.pip-', dir=root.parent) as tmp:
        install_env = dict(os.environ, TMPDIR=tmp, PYTHONNOUSERSITE='1')
        commands = ([sys.executable, '-m', 'venv', '--clear', str(root)],
                    [python, '-m', 'pip', '--isolated', 'install', '--no-cache-dir', '-r', str(REQUIREMENTS)],
                    [python, '-m', 'pip', '--isolated', 'check'])
        for command in commands:
            if run(command, env=install_env).returncode:
                raise SystemExit('Python environment setup failed. Use CPython 3.13 with the pinned builds and retry.')
    marker = root/'.requirements-sha256'
    staged = marker.with_suffix('.tmp')
    staged.write_text(file_digest(REQUIREMENTS)+'\n')
    staged.replace(marker)
    say(f'  Python environment installed in {time.monotonic() - start:.1f} s')


# ----------------------------------------------------------------------------- step 2

def data_step(args, cfg):
    say('== Step 2: raw data')
    rows = selected_rows(args)
    ok, total = present_counts(args.raw_root, rows)
    command = [sys.executable, str(HERE/'download_raw.py'), '--raw-root', str(args.raw_root),
               '--workers', cfg['workers']]
    for name in ('smallest', 'limit_files', 'months', 'datasets'):
        value = getattr(args, name)
        if value is not None:
            command += ['--'+name.replace('_', '-'), str(value)]
    if args.skip_download:
        command.append('--verify-only')
    plan(args, f'{ok}/{total} files present with the right size; check frozen hashes with: ' + ' '.join(command))
    if not args.dry_run and run(command).returncode:
        raise SystemExit('Raw data step incomplete. Inspect the archive messages and rerun.')


# ----------------------------------------------------------------------------- step 3

def release_step(args):
    """Read-only release copy of this checkout inside the work directory. Returns (release dir, id)."""
    digest = tree_digest(REPO)[:16]  # same value as in pipeline_step; cheap
    release = args.workdir / 'release' / digest
    if release.exists():
        if tree_digest(release)[:16] != digest:
            raise SystemExit(f'Release copy {release} no longer matches its source; refusing to use it. '
                             'Move it away (nothing is deleted automatically) and rerun.')
        say(f'  release copy exists and matches: {release}')
        return release, digest
    plan(args, f'create read-only release copy {release}')
    if args.dry_run:
        return release, digest
    release.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix='.release-', dir=release.parent))
    try:
        copytree_writable(REPO, staging, ignore=ignore_copy, symlinks=True,
                          dirs_exist_ok=True, copy_function=shutil.copy2)
        if tree_digest(staging)[:16] != digest:
            raise SystemExit('Source changed during the release copy. Retry from a stable checkout.')
        make_read_only(staging)
        staging.rename(release)
    finally:
        if staging.exists():
            make_writable(staging)
            shutil.rmtree(staging)
    return release, digest


def launcher_command(args, cfg, release, resume):
    cmd = [sys.executable, str(release / PIPELINE_ENTRY), '--raw-root', str(args.raw_root),
           '--run-root', str(args.run_root), '--max-array-tasks', cfg['max_array_tasks'],
           '--max-running', cfg['max_running'], '--group-mode', 'parallel',
           '--max-concurrent-jobs', cfg['concurrent_jobs'], '--max-concurrent-cpus', cfg['concurrent_cpus'],
           '--submit-limit-wait-seconds', cfg['submit_wait']]
    if resume:
        cmd.append('--resume')
    if args.prune:
        cmd.append('--prune')
    if cfg['partition']:
        cmd += ['--partition', cfg['partition']]
    if cfg['qos']:
        cmd += ['--qos', cfg['qos']]
    if cfg['account']:
        cmd += ['--account', cfg['account']]
    return cmd + args.launcher_args + (['--no-rebalance'] if args.local else [])


def launcher_env(args, cfg):
    e = dict(os.environ)
    e.update(FIN516_VENV_PYTHON=str(venv_python(args)) if os.access(venv_python(args), os.X_OK) else sys.executable,
             FIN516_PARTITION=cfg['partition'], FIN516_QOS=cfg['qos'], FIN516_ACCOUNT=cfg['account'],
             PYTHONDONTWRITEBYTECODE='1')
    for key in ('FIN516_RUN_ROOT', 'FIN516_PACKAGE_DIR', 'FIN516_DATA_DIR', 'FIN516_WORK_DIR',
                'FIN516_RESULTS_DIR', 'FIN516_PAPER_DIR', 'FIN516_RAW_DIR', 'FIN516_RAW_ROOT', 'FIN516_MODE'):
        e.pop(key, None)  # the launcher sets these for the run
    return e


def pipeline_step(args, cfg):
    say('== Step 3: pipeline on this machine' if args.local else '== Step 3: pipeline on Slurm')
    digest = tree_digest(REPO)[:16]
    release = args.workdir / 'release' / digest
    state = load_state(args)
    run_has_content = args.run_root.exists() and any(args.run_root.iterdir())
    if run_has_content:
        if state.get('release_id') != digest or Path(state.get('run_root', '')) != args.run_root:
            raise SystemExit(
                f'Run root {args.run_root} is not empty and does not belong to this release '
                f'(recorded release: {state.get("release_id", "none")}, this checkout: {digest}). '
                'Refusing to touch it. Use a different --workdir/--run-root, or check out the release that started it.')
        if state.get('raw_root') != str(args.raw_root):
            raise SystemExit('The raw archive root changed. Resume with the original root.')
        if bool(state.get('local')) != args.local:
            raise SystemExit('Resume with the scheduler used when this run started.')
        if (args.run_root / 'work/prune.json').exists():
            raise SystemExit('This run was pruned and cannot be resumed; use a new --run-root.')
    release, digest = release_step(args)
    resume = run_has_content
    cmd = launcher_command(args, cfg, release, resume)
    plan(args, ('resume ' if resume else 'start ') + 'the launcher: ' + ' '.join(cmd))
    if args.dry_run:
        return
    save_state(args, dict(state, release_id=digest, release=str(release), run_root=str(args.run_root),
                          raw_root=str(args.raw_root), local=args.local,
                          started=state.get('started') or time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                          prune=bool(args.prune)))
    args.run_root.parent.mkdir(parents=True, exist_ok=True)
    if args.local:
        ensure_daemon(args.run_root / LOCAL_SCHEDULER_DIR, *args.local_capacity)
    code = run(cmd, env=launcher_env(args, cfg)).returncode
    if code:
        raise SystemExit(f'The launcher stopped with exit status {code}. Fix the cause named above and rerun the same command; it resumes.')


def launcher_plan(args, cfg):
    result = run(launcher_command(args, cfg, REPO, False) + ['--dry-run'], env=launcher_env(args, cfg),
                 capture_output=True)
    if result.returncode:
        raise SystemExit(f'Launcher plan failed:\n{result.stderr.strip()}')
    nodes = [json.loads(line) for line in result.stdout.splitlines() if line.startswith('{"')]
    stages = {node['node'].split('.')[0] for node in nodes}
    scheduler = 'local' if args.local else 'Slurm'
    say(f'Plan: {len(stages)} stages, {len(nodes)} {scheduler} jobs/arrays, {sum(n["tasks"] for n in nodes)} tasks')
    if args.dry_run:
        for node in nodes:
            say(f'  {node["node"]}: {node["tasks"]} tasks, {node["resources"]}, '
                f'throttle {node.get("throttle", 1)}, dependencies {node["dependencies"]}')
        if result.stderr:
            say(result.stderr.rstrip())
    return nodes


# ----------------------------------------------------------------------------- status

FAILED_STATES = {'FAILED', 'CANCELLED', 'TIMEOUT', 'OUT_OF_MEMORY', 'NODE_FAIL', 'BOOT_FAIL',
                 'DEADLINE', 'PREEMPTED', 'REVOKED', 'SPECIAL_EXIT'}


def records(directory, pattern='*.json'):
    return {path.stem: json.loads(path.read_text()) for path in directory.glob(pattern)}


def receipt_from_job(receipt, job):
    return str(job) in {str(receipt.get('job_id')), str(receipt.get('array_job_id'))}


def pipeline_progress(run_root):
    work = run_root / 'work'
    submission = work / 'submission.json'
    if not submission.is_file():
        return None
    nodes = json.loads(submission.read_text())
    index_file = work / 'job_index.json'
    index = json.loads(index_file.read_text()) if index_file.is_file() else {}
    receipts = records(work/'receipts')
    failures = records(work/'failures')
    by_stage, missing, errors, jobs = {}, {}, [], {}
    for item in nodes:
        node = item['node']
        stage = node.split('.')[0]
        entry = index.get(node, {})
        job = str(item.get('job_id') or entry.get('job_id') or '')
        if 'task_ids' not in item:
            # Older plans shortened tasks for a partial retry. The index kept
            # the original task count and the submitted task file kept its indices.
            taskfile = work/'tasks'/(node+'.json')
            if not taskfile.is_file():
                raise SystemExit(f'Resume this run to reconstruct the planned task IDs for {node}.')
            ids = [task['id'] for task in json.loads(taskfile.read_text())]
        else:
            ids = item['task_ids']
        pending = set(item.get('array_indices', range(len(ids)))) if not item.get('reused_receipts') else set()
        summary = by_stage.setdefault(stage, dict(done=0, total=0))
        summary['total'] += len(ids)
        if job:
            jobs[job] = node
        for i, task in enumerate(ids):
            label = f'{node}.{task.replace("/", "_")}'
            receipt = receipts.get(label)
            if (receipt and receipt.get('status', 'succeeded') == 'succeeded'
                    and (i not in pending or receipt_from_job(receipt, job))):
                summary['done'] += 1
                continue
            missing.setdefault(job, []).append(label)
            failure = failures.get(label)
            if failure and receipt_from_job(failure, job):
                errors.append(f'{label}, job {job}: {failure.get("reason", "task failed")}')
    return by_stage, errors, missing, jobs


def job_base(identifier):
    return re.split(r'[_+.\[]', identifier, maxsplit=1)[0]


def live_jobs(jobs):
    if not jobs:
        return []
    result = run(['squeue', '-h', '-u', pwd.getpwuid(os.getuid()).pw_name, '-o', '%i|%j|%T|%R'],
                 capture_output=True)
    if result.returncode:
        raise SystemExit(f'squeue failed while monitoring this run: {result.stderr.strip()}')
    return [parts for parts in (line.split('|', 3) for line in result.stdout.splitlines())
            if len(parts) == 4 and job_base(parts[0]) in jobs]


def scheduler_problems(jobs, missing, queued, local=False):
    active = {job_base(row[0]) for row in queued}
    problems = [f'{jobs[job_base(job)]}, job {job}: {state} ({reason})'
                for job, _, state, reason in queued
                if reason == 'DependencyNeverSatisfied' or state in FAILED_STATES]
    pending_ids = sorted(set(missing) & jobs.keys())
    if not pending_ids:
        return problems, set()
    fields = 'JobID%64,State%32,ExitCode' + (',Reason' if local else '')
    result = run(['sacct', '-X', '-n', '-P', '-j', ','.join(pending_ids), '-o', fields],
                 capture_output=True)
    if result.returncode:
        raise SystemExit(f'sacct failed for run jobs {",".join(pending_ids)}: {result.stderr.strip()}')
    for line in result.stdout.splitlines():
        parts = line.split('|')
        if len(parts) < 3 or not parts[1].strip() or job_base(parts[0].strip()) not in jobs:
            continue
        job, state, code = (part.strip() for part in parts[:3])
        if state.split()[0].rstrip('+') in FAILED_STATES:
            detail = f'exit {code}'
            if local and len(parts) > 3 and parts[3].strip():
                detail += f', {parts[3].strip()}'
            problems.append(f'{jobs[job_base(job)]}, job {job}: {state} ({detail})')
    return problems, set(pending_ids) - active


def final_outputs(run_root):
    pdf = run_root / 'render/paper/build/main.pdf'
    return dict(pdf=pdf, ledger=run_root / 'results/ledger', tables=run_root / 'results',
                comparison=run_root / 'work/comparison', pdf_comparison=run_root / 'work/pdf_comparison')


def status(args):
    state = load_state(args)
    say(f'Work directory : {args.workdir}')
    say(f'Release        : {state.get("release_id", "not created yet")}')
    background = background_process(args)
    if background:
        say(f'Background run : {background["host"]} pid {background["pid"]}; log {args.workdir}/logs/run_all.log')
    runtime = 'prepared' if environment_ready(args) else 'not prepared'
    say(f'Python venv    : {runtime}')
    ok, total = present_counts(args.raw_root, read_manifest())
    say(f'Raw data       : {ok}/{total} files present with the right size (hash check: run with --download-only)')
    if args.local:
        state_dir = args.run_root / LOCAL_SCHEDULER_DIR
        active = daemon_active(state_dir)
        info = {}
        if active:
            try:
                info = scheduler_request(state_dir, 'info')
            except OSError:
                # The daemon may have stopped since the lock check.
                active = daemon_active(state_dir)
        cpus, mem = info['capacity'] if info else capacity(args.local_cpus, args.local_mem_gib, True)
        detected = machine_description()
        enforced = info.get('enforce_memory', False) if info else enforce_memory()
        say(f'Detected limits: {detected}')
        say(f'Local budget   : {cpus} CPUs, {mem / 1024:.2f} GiB RAM. Memory enforcement: {"on" if enforced else "off"}.')
        result = run(['sacct', '-X', '-n', '-P', '-o', 'State'], capture_output=True, check=True)
        states = result.stdout.splitlines()
        say(f'Local scheduler: {"running" if active else "stopped"}')
        say(f'Local tasks    : {states.count("PENDING")} queued, {states.count("RUNNING")} running, '
            f'{states.count("COMPLETED")} done, {sum(s in FAILED_STATES for s in states)} failed or cancelled')
    if (args.run_root/'work/submission_pending.json').exists():
        say('Submission    : in progress or interrupted; resume to finish submitting')
    progress = pipeline_progress(args.run_root)
    if progress is None:
        say('Pipeline       : not submitted yet')
        return 0
    by_stage, failures, missing, job_nodes = progress
    order = json.loads((HERE / 'pipeline/stages.json').read_text())['stage_order'] + ['prune']
    say('Pipeline stages (receipts / tasks):')
    finished = 0
    for stage in order:
        if stage not in by_stage:
            continue
        s = by_stage[stage]
        mark = 'done   ' if s['done'] >= s['total'] else ('partial' if s['done'] else 'waiting')
        finished += s['done'] >= s['total']
        say(f'  {mark} {stage:<18} {s["done"]:>5}/{s["total"]}')
    say(f'Planned stages finished: {finished}/{len(by_stage)}')
    jobs = live_jobs(job_nodes)
    problems, vanished = scheduler_problems(job_nodes, missing, jobs, local=args.local)
    failures.extend(problems)
    if vanished and not problems:
        failures.append('Jobs left the queue without receipts: ' +
                        ', '.join(f'{job_nodes[job]} ({job})' for job in sorted(vanished)))
    if '' in missing:
        failures.append('Missing receipts with no submitted job: ' + ', '.join(missing['']))
    states = {}
    for _, _, st, _ in jobs:
        states[st] = states.get(st, 0) + 1
    say('Jobs in queue  : ' + (', '.join(f'{v} {k}' for k, v in sorted(states.items())) or 'none'))
    say(f'Failed tasks   : {len(failures)}' + (' -> ' + ', '.join(failures[:10]) if failures else ''))
    if not (failures or missing or jobs or (args.run_root/'work/submission_pending.json').exists()):
        report_completed(args, by_stage)
    elif failures:
        if error := publish_finished_pdf(args, by_stage):
            say(error)
    return 1 if failures else 0


# ----------------------------------------------------------------------------- finish

def wait_and_report(args):
    say('== Step 4: wait for the jobs and report')
    absent_since = {}
    # Allow time for Slurm accounting and shared directory caches to catch up.
    receipt_grace_seconds = 60
    scheduler = 'the local queue' if args.local else 'Slurm'
    while True:
        if (args.run_root/'work/submission_pending.json').exists():
            raise SystemExit('Launcher submission was interrupted. Rerun it before waiting for completion.')
        progress = pipeline_progress(args.run_root)
        if progress is None:
            raise SystemExit('No submission record found.')
        by_stage, errors, missing, job_nodes = progress
        total = sum(stage['total'] for stage in by_stage.values())
        done = sum(stage['done'] for stage in by_stage.values())
        queued = live_jobs(job_nodes)
        problems, absent = scheduler_problems(job_nodes, missing, queued, local=args.local)
        errors.extend(problems)
        now = time.monotonic()
        absent_since = {job: absent_since.get(job, now) for job in absent}
        for job, since in sorted(absent_since.items()):
            if now - since >= receipt_grace_seconds:
                errors.append(f'{job_nodes[job]}, job {job}: left {scheduler} without receipts for {", ".join(missing[job][:4])}')
        if '' in missing:
            errors.append('Missing receipts with no submitted job: ' + ', '.join(missing['']))
        say(f'[{time.strftime("%H:%M:%S")}] receipts {done}/{total}, queue entries {len(queued)}, failures {len(errors)}')
        if errors:
            if error := publish_finished_pdf(args, by_stage):
                errors.append(error)
            raise SystemExit('\n'.join(errors) + '\nSee work/logs under the run root. Fix the cause and rerun.')
        if not missing and not queued:
            break
        if args.local and not daemon_active(args.run_root / LOCAL_SCHEDULER_DIR):
            raise SystemExit('Local scheduler stopped. Rerun the same command to resume.')
        time.sleep(min(args.poll_seconds, 30) if absent else args.poll_seconds)
    return report_completed(args, by_stage)


def report_completed(args, by_stage):
    if 'comparison' in by_stage:
        return report(args)
    else:
        if 'PDF' in by_stage:
            publish_pdf(args, final_outputs(args.run_root)['pdf'])
        say('The submitted stages are complete. The comparison stage was outside this run.')
    return 0


def publish_finished_pdf(args, by_stage):
    stage = by_stage.get('PDF')
    if stage and stage['done'] == stage['total']:
        try:
            publish_pdf(args, final_outputs(args.run_root)['pdf'])
        except SystemExit as error:
            return str(error)


def recorded_hash(root, stage, path):
    relative = path.relative_to(root).as_posix()
    hashes = {record['outputs'][relative]['sha256']
              for record in records(root/'work/receipts', f'{stage}.*.json').values()
              if record.get('status', 'succeeded') == 'succeeded'
              and relative in record.get('outputs', {})}
    if len(hashes) != 1 or not path.is_file() or file_digest(path) not in hashes:
        raise SystemExit(f'SHA256 does not match the {stage} receipt for {path}.')
    return hashes.pop()


def publish_pdf(args, pdf):
    pdf_digest = recorded_hash(args.run_root, 'PDF', pdf)
    out = args.workdir / 'output'
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.publish-', dir=out) as temporary:
        staged = Path(temporary) / 'main.pdf'
        shutil.copyfile(pdf, staged)
        if file_digest(staged) != pdf_digest:
            raise SystemExit(f'SHA256 changed while copying {pdf}.')
        staged.replace(out/'main.pdf')
    say(f'  Paper PDF        : {pdf}  (copy: {out / "main.pdf"})')


def report(args):
    outputs = final_outputs(args.run_root)
    publish_pdf(args, outputs['pdf'])
    directory = outputs['comparison']
    files = [directory/name for name in ('comparison.json', 'report.txt', 'cells.csv.gz',
                                         'paper_precision.json', 'paper_precision.txt')]
    comparison, details, cells, precision, precision_text = files
    for path in files:
        recorded_hash(args.run_root, 'comparison', path)
    verdict = json.loads(precision.read_text())['verdict']
    if verdict not in {'PASS', 'FAIL'}:
        raise SystemExit(f'Unknown paper precision result: {precision}')
    summary = json.loads(comparison.read_text())['summary']
    script = HERE/'code/06_paper_assets/summarize_comparison.py'
    result = run([sys.executable, str(script), str(cells), '--summary-only'], capture_output=True)
    if result.returncode:
        raise SystemExit(f'Could not summarize {cells}: {result.stderr.strip()}')
    differs = verdict == 'FAIL' or summary['failed'] > 0
    say('Completed with paper differences.' if differs else 'Completed with a matching paper.')
    say(result.stdout.rstrip())
    failed = summary['failed']
    count = '1 cell differs outside its' if failed == 1 else f'{failed:,} cells differ outside their'
    say(f'  {count} class tolerance. Details: {details} and {cells}')
    say(f'  {precision_text.read_text().splitlines()[0]} ({precision_text})')
    for label, key in (('Ledger', 'ledger'), ('Result tables', 'tables'),
                       ('Comparison', 'comparison'), ('PDF comparison', 'pdf_comparison')):
        say(f'  {label:<17}: {outputs[key]}')
    return 2 if differs else 0


# ----------------------------------------------------------------------------- main

def process_identity(pid):
    fields = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
    if fields[0] == 'Z':
        raise ValueError('Process exited')
    return [Path('/proc/sys/kernel/random/boot_id').read_text().strip(), fields[19]]


def background_process(args):
    try:
        record = json.loads((args.workdir/'run_all.pid').read_text())
        if record['host'] != socket.gethostname():
            return dict(record, host=record['host']+' (status unknown)')
        return record if record['identity'] == process_identity(record['pid']) else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def detach(args):
    args.workdir.mkdir(parents=True, exist_ok=True)
    pid_file = args.workdir / 'run_all.pid'
    background = background_process(args)
    if background and background['host'] == socket.gethostname():
        raise SystemExit(f'A background run is already active (pid {background["pid"]}).')
    (args.workdir / 'logs').mkdir(exist_ok=True)
    log = args.workdir / 'logs' / 'run_all.log'
    argv = [a for a in sys.argv[1:] if a != '--detach']
    with open(log, 'ab') as stream:
        child = subprocess.Popen([sys.executable, str(Path(__file__).resolve())] + argv, stdout=stream,
                                 stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
    try:
        identity = process_identity(child.pid)
    except (OSError, ValueError):
        raise SystemExit(f'The background process exited during startup. See {log}.')
    pid_file.write_text(json.dumps(dict(pid=child.pid, host=socket.gethostname(), identity=identity))+'\n')
    say(f'Started in the background (pid {child.pid}). You can log out.')
    say(f'  log   : {log}')
    say(f'  status: bash {HERE / "run_all.sh"} --workdir {args.workdir} --status')
    return 0


def main(argv=None):
    args = parse(sys.argv[1:] if argv is None else argv)
    cfg = settings()
    if args.local:
        state = args.run_root / LOCAL_SCHEDULER_DIR
        if args.stop:
            say('Local scheduler stopped.' if stop_daemon(state) else 'Local scheduler is already stopped.')
            return 0
        os.environ.update(FIN516_LOCAL_STATE=str(state), FIN516_LOCAL_PYTHON=sys.executable,
                          PATH=str(HERE / 'local_scheduler/bin') + os.pathsep + env('PATH'))
    if args.status:
        return status(args)
    if args.local:
        args.local_capacity = capacity(args.local_cpus, args.local_mem_gib, args.allow_overcommit)
        cfg['concurrent_cpus'] = str(min(int(cfg['concurrent_cpus']), args.local_capacity[0]))
    start = STEPS.index(args.from_stage)
    stop = STEPS.index(args.to_stage)
    if args.download_only:
        stop = min(stop, STEPS.index('data'))
    todo = STEPS[start:stop + 1]
    if args.detach and not args.dry_run and todo != ['preflight']:
        return detach(args)
    say(f'fin516 run on {socket.gethostname()}; work directory {args.workdir}')
    if args.skip_download:
        say('  (--skip-download: verify the required inputs without fetching)')
    nodes = launcher_plan(args, cfg) if 'pipeline' in todo else []
    stages = {node['node'].split('.')[0] for node in nodes}
    if args.download_only:
        todo = [step for step in todo if step != 'environment']
    if nodes and 'R' not in stages:
        todo = [step for step in todo if step != 'data']
    if nodes and stages <= {'init'}:
        todo = [step for step in todo if step != 'environment']
    preflight(args, cfg, todo, nodes)
    if todo == ['preflight']:
        return 0
    if not args.dry_run:
        args.workdir.mkdir(parents=True, exist_ok=True)
        lock = open(args.workdir / '.run_all.lock', 'a')
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit('Another run_all process is using this work directory.')
    if 'environment' in todo or stages - {'init'}:
        environment_step(args, install='environment' in todo and not args.skip_download)
    if 'R' in stages and 'data' not in todo:
        from download_raw import main as download
        plan(args, f'verify frozen raw archives under {args.raw_root}')
        if not args.dry_run and download(['--raw-root', str(args.raw_root), '--workers', cfg['workers'], '--verify-only']):
            raise SystemExit('Raw inputs do not match the frozen manifest.')
    if 'data' in todo:
        data_step(args, cfg)
    if args.download_only:
        say('Download-only: stopping before the pipeline.')
        return 0
    if 'pipeline' in todo:
        pipeline_step(args, cfg)
    if args.dry_run:
        if 'finish' in todo and not args.no_wait:
            plan(args, 'monitor the submitted stages and publish the verified paper when complete')
        return 0
    if 'finish' not in todo:
        return 0
    if args.no_wait:
        say(f'Submitted. Check progress with: bash {HERE / "run_all.sh"} --workdir {args.workdir} --status')
        return 0
    return wait_and_report(args)


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (ValueError, ConnectionError) as error:
        sys.exit(str(error))
