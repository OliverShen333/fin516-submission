#!/usr/bin/env python3
"""One command from a blank environment to the whole paper.

Use through run_all.sh, which loads the Python module first:

    bash replication/run_all.sh --workdir /path/to/large/disk/fin516

Steps, in order:
  preflight   Slurm, modules, Python, network, free space
  wheelhouse  hash-locked offline wheels (login node, needs network)
  data        every file of raw_data_manifest.csv, resumable and hash-verified
  pipeline    read-only release copy, then the Slurm launcher (all stages through the paper PDF)
  finish      wait for the jobs, print where the PDF, ledger, tables and comparison are

Everything lives under one work directory:
  raw/  wheelhouse/  release/<id>/  run/  logs/  output/  run_all_state.json

The command is idempotent. Running it again continues; nothing is deleted.
"""
import argparse
import csv
import fcntl
import hashlib
import json
import os
import re
import shutil
import socket
import stat
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent          # replication/
REPO = HERE.parent                              # repository root
STEPS = ['preflight', 'wheelhouse', 'data', 'pipeline', 'finish']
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
        description='Blank environment to the whole paper: wheels, raw data, Slurm pipeline, PDF.',
        epilog='Arguments after "--" go to replication/pipeline/run.py unchanged.')
    p.add_argument('--workdir', type=Path, default=env('FIN516_WORKDIR') or None,
                   help='Single directory for everything (or set FIN516_WORKDIR)')
    p.add_argument('--raw-root', type=Path, default=None,
                   help='Raw archive root, default <workdir>/raw (holds binance/...)')
    p.add_argument('--run-root', type=Path, default=None,
                   help='Pipeline run root, default <workdir>/run')
    p.add_argument('--wheelhouse', type=Path, default=None,
                   help='Wheel directory, default <workdir>/wheelhouse')
    p.add_argument('--dry-run', action='store_true', help='Print every step and change nothing')
    p.add_argument('--download-only', action='store_true', help='Stop after the wheelhouse and data steps')
    p.add_argument('--skip-download', action='store_true', help='Do not download; the files must already verify')
    p.add_argument('--detach', action='store_true', help='Run in the background with a log file; you may log out')
    p.add_argument('--status', action='store_true', help='Show progress and exit')
    p.add_argument('--from-stage', choices=STEPS, default='preflight',
                   help='Skip the steps before this one: ' + ', '.join(STEPS))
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
    args.launcher_args = extra
    if args.workdir is None:
        p.error('give --workdir DIR or set FIN516_WORKDIR')
    args.workdir = args.workdir.expanduser().resolve()
    w = args.workdir
    args.raw_root = (args.raw_root.expanduser().resolve() if args.raw_root else w / 'raw')
    args.run_root = (args.run_root.expanduser().resolve() if args.run_root else w / 'run')
    args.wheelhouse = (args.wheelhouse.expanduser().resolve() if args.wheelhouse else w / 'wheelhouse')
    args.subset = bool(args.limit_files or args.smallest or args.months or args.datasets)
    if args.subset:
        args.download_only = True
    return args


def settings():
    return dict(
        module=env('FIN516_PYTHON_MODULE', 'anaconda3/2025.12'),
        partition=env('FIN516_PARTITION'), qos=env('FIN516_QOS'), account=env('FIN516_ACCOUNT'),
        max_array_tasks=env('FIN516_MAX_ARRAY_TASKS', '32'), max_running=env('FIN516_MAX_RUNNING', '8'),
        workers=env('FIN516_DOWNLOAD_WORKERS', '8'),
        need_raw=float(env('FIN516_NEED_RAW_GIB', '96')), need_run=float(env('FIN516_NEED_RUN_GIB', '170')),
        python_required=env('FIN516_PYTHON_REQUIRED', '3.13'),
    )


# ----------------------------------------------------------------------------- helpers

def read_manifest():
    with open(HERE / 'raw_data_manifest.csv', newline='') as handle:
        return list(csv.DictReader(handle))


def selected_rows(args):
    rows = read_manifest()
    for r in rows:
        r['size'] = int(r['size'])
    if args.datasets:
        rows = [r for r in rows if r['dataset'] in args.datasets.split(',')]
    if args.months:
        rows = [r for r in rows if r['date'] in args.months.split(',')]
    if args.smallest:
        rows = sorted(rows, key=lambda r: r['size'])[:args.smallest]
    if args.limit_files:
        rows = rows[:args.limit_files]
    return rows


def run(cmd, **kw):
    return subprocess.run(cmd, text=True, **kw)


def wheelhouse_ok(path):
    if not path.is_dir():
        return False
    r = run([sys.executable, str(HERE / 'pipeline/verify_wheelhouse.py'), '--wheelhouse', str(path)],
            capture_output=True)
    return r.returncode == 0


def present_counts(raw, rows):
    """Cheap check (existence and size only) used by dry run and status."""
    ok = sum(1 for r in rows if (raw / r['path']).is_file() and (raw / r['path']).stat().st_size == r['size'])
    return ok, len(rows)


def parse_size(text):
    m = re.match(r'([\d.]+)\s*([KMGT]?)i?B', text)
    if not m:
        return None
    return float(m.group(1)) * {'': 1, 'K': 2 ** 10, 'M': 2 ** 20, 'G': 2 ** 30, 'T': 2 ** 40}[m.group(2)]


def free_gib(path):
    """Free space in GiB below the soft quota (checkquota) and by the file system, whichever is smaller."""
    probe = path
    while not probe.exists():
        probe = probe.parent
    free = shutil.disk_usage(probe).free / GIB
    source = 'file system'
    if shutil.which('checkquota'):
        out = run(['checkquota'], capture_output=True)
        best = None
        for line in out.stdout.splitlines():
            m = re.search(r'(/\S+)\s+([\d.]+\s*[KMGT]?i?B)\s+([\d.]+\s*[KMGT]?i?B)', line)
            if m and str(probe.resolve()).startswith(m.group(1)):
                if best is None or len(m.group(1)) > len(best[0]):
                    best = (m.group(1), parse_size(m.group(2)), parse_size(m.group(3)))
        if best and best[1] is not None and best[2] is not None:
            quota_free = (best[2] - best[1]) / GIB
            if quota_free < free:
                free, source = quota_free, f'quota on {best[0]} (checkquota)'
    return free, source


def tree_digest(root):
    """Digest of relative paths and contents of a source tree (git data and caches excluded)."""
    h = hashlib.sha256()
    for path in sorted(root.rglob('*')):
        rel = path.relative_to(root)
        if '.git' in rel.parts or '__pycache__' in rel.parts or path.is_dir():
            continue
        h.update(str(rel).encode() + b'\0')
        if path.is_symlink():
            h.update(b'L' + os.readlink(path).encode())
        else:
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


def make_writable(root):
    for current, dirs, files in os.walk(root):
        Path(current).chmod(Path(current).stat().st_mode | stat.S_IWUSR)
        for name in files:
            f = Path(current) / name
            if not f.is_symlink():
                f.chmod(f.stat().st_mode | stat.S_IWUSR)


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

def preflight(args, cfg, todo):
    say('== Step 0: preflight')
    problems, warnings = [], []
    for tool in ('sbatch', 'squeue', 'sacct', 'scancel'):
        path = shutil.which(tool)
        say(f'  slurm {tool}: {path or "MISSING"}')
        if not path:
            problems.append(f'Slurm command "{tool}" not found. Run this on the login node of a Slurm cluster.')
    loaded = env('LOADEDMODULES')
    say(f'  python module: {cfg["module"]} (loaded: {loaded or "none"})')
    if cfg['module'] and cfg['module'] not in loaded.split(':'):
        warnings.append(f'Module {cfg["module"]} is not loaded in this shell; start through run_all.sh '
                        'or set FIN516_PYTHON_MODULE to a module that exists here.')
    version = f'{sys.version_info[0]}.{sys.version_info[1]}'
    say(f'  python: {sys.executable} {sys.version.split()[0]}')
    if version != cfg['python_required']:
        problems.append(f'Python {cfg["python_required"]} is required for the locked wheels, found {version}. '
                        'Load the right module (FIN516_PYTHON_MODULE) or set FIN516_PYTHON to a matching interpreter.')
    for tool in ('pdflatex', 'bibtex'):
        if not shutil.which(tool):
            warnings.append(f'{tool} is not on the login node PATH; the paper build needs it on the compute nodes.')
    if shutil.which('checkquota'):
        say('  quota tool: checkquota')
    rows = selected_rows(args)
    have = sum(1 for r in rows if (args.raw_root / r['path']).is_file()
               and (args.raw_root / r['path']).stat().st_size == r['size'])
    missing_raw = sum(r['size'] for r in rows if not ((args.raw_root / r['path']).is_file()
                                                     and (args.raw_root / r['path']).stat().st_size == r['size'])) / GIB
    need_net = (not args.skip_download) and (missing_raw > 0 or not args.wheelhouse.is_dir())
    if need_net and not args.skip_network_check:
        for url in ('https://data.binance.vision/data/futures/um/monthly/fundingRate/BTCUSDT/BTCUSDT-fundingRate-2020-01.zip',
                    'https://download.pytorch.org/whl/cpu/'):
            try:
                req = urllib.request.Request(url, method='HEAD', headers={'User-Agent': 'fin516-preflight/1'})
                with urllib.request.urlopen(req, timeout=20) as resp:
                    say(f'  network {url.split("/")[2]}: HTTP {resp.status}')
            except Exception as exc:  # noqa: BLE001 - any failure is reported the same way
                problems.append(f'No outbound network to {url.split("/")[2]} from this node ({exc}). '
                                'Downloads run on the login node; compute nodes have no network.')
    else:
        say('  network: not needed (files already present or --skip-download)' if not need_net else '  network: check skipped')
    # space
    run_present = args.run_root.exists() and any(args.run_root.iterdir())
    need = 0.0
    if not args.skip_download:
        if 'data' in todo:
            need += missing_raw
        if 'wheelhouse' in todo and not args.wheelhouse.is_dir():
            need += 1
    if 'pipeline' in todo and not args.download_only and not run_present:
        need += cfg['need_run']
    free, source = free_gib(args.workdir)
    say(f'  raw files present: {have}/{len(rows)}; still to download: {missing_raw:.1f} GiB')
    say(f'  free space: {free:.1f} GiB ({source}); needed now: {need:.1f} GiB '
        f'(blank directory in total: raw {cfg["need_raw"]:.0f} + run {cfg["need_run"]:.0f} GiB)')
    if need > free and not args.skip_space_check:
        problems.append(f'Not enough free space: {need:.1f} GiB needed, {free:.1f} GiB available under {args.workdir}. '
                        'Choose another --workdir, free space, or pass --skip-space-check at your own risk.')
    for w in warnings:
        say(f'  WARNING: {w}')
    if problems:
        for pr in problems:
            say(f'  PROBLEM: {pr}')
        if args.dry_run:
            say('  (dry run: continuing although the preflight would stop a real run)')
            return
        raise SystemExit('Preflight failed; nothing was changed.')
    say('  preflight ok')


# ----------------------------------------------------------------------------- step 1

def wheelhouse_step(args, cfg):
    say('== Step 1: offline wheelhouse')
    if wheelhouse_ok(args.wheelhouse):
        say(f'  wheelhouse verified: {args.wheelhouse}')
        return
    if args.skip_download:
        raise SystemExit(f'--skip-download but the wheelhouse {args.wheelhouse} does not verify')
    cmd = [sys.executable, str(HERE / 'pipeline/download_wheelhouse.py'), '--wheelhouse', str(args.wheelhouse)]
    plan(args, 'download hashed wheels: ' + ' '.join(cmd))
    if args.dry_run:
        return
    args.wheelhouse.mkdir(parents=True, exist_ok=True)
    if run(cmd).returncode:
        raise SystemExit('Wheelhouse download failed; rerun the same command to retry.')


# ----------------------------------------------------------------------------- step 2

def load_verifier():
    import importlib.util
    spec = importlib.util.spec_from_file_location('fin516_download_raw', HERE / 'download_raw.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def verify_rows(args, rows, cfg):
    """Hash every selected file against the manifest. Returns the rows that do not verify."""
    from concurrent.futures import ThreadPoolExecutor
    module = load_verifier()
    with ThreadPoolExecutor(max_workers=int(cfg['workers'])) as pool:
        flags = list(pool.map(lambda r: module.is_verified(args.raw_root / r['path'], r), rows))
    return [r for r, ok in zip(rows, flags) if not ok]


def data_step(args, cfg):
    """Download with the package's acquire.py, verify size and SHA256 of every file with download_raw.py."""
    say('== Step 2: raw data')
    rows = selected_rows(args)
    ok, total = present_counts(args.raw_root, rows)
    pending_file = args.workdir / 'state' / 'pending_manifest.json'
    acquire = [sys.executable, str(HERE / 'code/01_data/legacy/acquire.py'), '--manifest', str(pending_file),
               '--workers', cfg['workers']]
    plan(args, f'{ok}/{total} files present with the right size (all are hash-checked on a real run); '
               f'missing ones are fetched with: FIN516_RAW_DIR={args.raw_root} '
               f'FIN516_DATA_DIR={args.workdir / "receipts"} ' + ' '.join(acquire))
    if args.dry_run:
        return
    args.raw_root.mkdir(parents=True, exist_ok=True)
    say(f'  verifying {total} files (size and SHA256)')
    pending = verify_rows(args, rows, cfg)
    say(f'  verified: {total - len(pending)}; to fetch: {len(pending)}')
    if pending and args.skip_download:
        raise SystemExit(f'--skip-download but {len(pending)} files do not verify, first: {pending[0]["path"]}')
    blocked = [r for r in pending if (args.raw_root / r['path']).exists()]
    if blocked:
        raise SystemExit(
            f'{len(blocked)} existing file(s) do not match raw_data_manifest.csv (size or SHA256), for example\n  '
            f'{args.raw_root / blocked[0]["path"]}\nNothing is overwritten or deleted. Move the file(s) away '
            f'(into a folder outside {args.raw_root}) and rerun the same command to fetch them again.')
    if pending:
        pending_file.parent.mkdir(parents=True, exist_ok=True)
        pending_file.write_text(json.dumps([{k: r[k] for k in ('dataset', 'date', 'url', 'size', 'path')} for r in pending], indent=1))
        e = dict(os.environ, FIN516_RAW_DIR=str(args.raw_root), FIN516_DATA_DIR=str(args.workdir / 'receipts'))
        for key in ('FIN516_MODE', 'FIN516_PACKAGE_DIR', 'FIN516_RUN_ROOT', 'FIN516_WORK_DIR'):
            e.pop(key, None)
        code = run(acquire, env=e).returncode
        still = verify_rows(args, pending, cfg)
        if code or still:
            raise SystemExit(f'Raw data step incomplete ({len(still)} files do not verify). Rerun the same command to continue.')
    say(f'  all {total} files verified against raw_data_manifest.csv')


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
    staging = release.parent / (digest + '.tmp')
    if staging.exists():
        make_writable(staging)
        shutil.rmtree(staging)
    shutil.copytree(REPO, staging, ignore=ignore_copy, symlinks=True)
    make_read_only(staging)
    staging.chmod(staging.stat().st_mode)  # keep read-only
    parent_mode = release.parent.stat().st_mode
    staging.rename(release)
    release.parent.chmod(parent_mode)
    return release, digest


def launcher_command(args, cfg, release, resume):
    cmd = [sys.executable, str(release / PIPELINE_ENTRY), '--raw-root', str(args.raw_root),
           '--run-root', str(args.run_root), '--max-array-tasks', cfg['max_array_tasks'],
           '--max-running', cfg['max_running'], '--group-mode', 'parallel']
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
    return cmd + args.launcher_args


def launcher_env(args, cfg):
    e = dict(os.environ)
    e.update(FIN516_WHEELHOUSE=str(args.wheelhouse), FIN516_PYTHON_MODULE=cfg['module'],
             FIN516_PARTITION=cfg['partition'], FIN516_QOS=cfg['qos'], FIN516_ACCOUNT=cfg['account'],
             PYTHONDONTWRITEBYTECODE='1')
    for key in ('FIN516_RUN_ROOT', 'FIN516_PACKAGE_DIR', 'FIN516_DATA_DIR', 'FIN516_WORK_DIR',
                'FIN516_RESULTS_DIR', 'FIN516_PAPER_DIR', 'FIN516_RAW_DIR', 'FIN516_MODE'):
        e.pop(key, None)  # the launcher sets these for the run
    return e


def pipeline_step(args, cfg):
    say('== Step 3: pipeline on Slurm')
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
        if (args.run_root / 'work/prune.json').exists():
            raise SystemExit('This run was pruned and cannot be resumed; use a new --run-root.')
    release, digest = release_step(args)
    resume = run_has_content
    cmd = launcher_command(args, cfg, release, resume)
    plan(args, ('resume ' if resume else 'start ') + 'the launcher: ' + ' '.join(cmd))
    if args.dry_run:
        complete, total = present_counts(args.raw_root, read_manifest_int())
        if complete == total:
            say('  raw files present; showing the launcher plan (read-only):')
            r = run(launcher_command(args, cfg, REPO, False) + ['--dry-run'], env=launcher_env(args, cfg),
                    capture_output=True)
            nodes = []
            for line in r.stdout.splitlines():
                if line.startswith('{') and '"node"' in line:
                    try:
                        nodes.append(json.loads(line))
                    except ValueError:
                        pass
            stages = {n['node'].split('.')[0] for n in nodes}
            say(f'  launcher dry run: exit {r.returncode}; {len(nodes)} Slurm jobs/arrays, '
                f'{sum(n["tasks"] for n in nodes)} tasks, {len(stages)} stages')
            for n in nodes[:2] + nodes[-2:]:
                say(f'    {n["node"]:<18} tasks={n["tasks"]} after={n["dependencies"]} {n["resources"]}')
            if r.returncode:
                say(r.stderr[-1500:])
        else:
            say(f'  raw files complete: {complete}/{total}; launcher plan not shown (run --download-only first)')
        return
    save_state(args, dict(state, release_id=digest, release=str(release), run_root=str(args.run_root),
                          raw_root=str(args.raw_root), wheelhouse=str(args.wheelhouse),
                          started=state.get('started') or time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                          prune=bool(args.prune)))
    args.run_root.parent.mkdir(parents=True, exist_ok=True)
    code = run(cmd, env=launcher_env(args, cfg)).returncode
    if code:
        raise SystemExit(f'The launcher stopped with exit status {code}. Fix the cause named above and rerun the same command; it resumes.')


def read_manifest_int():
    rows = read_manifest()
    for r in rows:
        r['size'] = int(r['size'])
    return rows


# ----------------------------------------------------------------------------- status

def receipts_for(work, node):
    return len(list((work / 'receipts').glob(node + '.*.json'))) + (1 if (work / 'receipts' / (node + '.json')).exists() else 0)


def pipeline_progress(run_root):
    work = run_root / 'work'
    try:
        nodes = json.loads((work / 'submission.json').read_text())
    except (OSError, ValueError):
        return None
    by_stage = {}
    for item in nodes:
        stage = item['node'].split('.')[0]
        s = by_stage.setdefault(stage, dict(done=0, total=0, nodes=0))
        s['total'] += item['tasks']
        s['done'] += min(item['tasks'], receipts_for(work, item['node']))
        s['nodes'] += 1
    failures = sorted(p.stem for p in (work / 'failures').glob('*.json')) if (work / 'failures').is_dir() else []
    return by_stage, failures


def live_jobs():
    r = run(['squeue', '-h', '-u', env('USER'), '-o', '%i|%j|%T|%M'], capture_output=True)
    out = []
    for line in r.stdout.splitlines():
        parts = line.split('|')
        if len(parts) == 4 and parts[1].startswith('fin516-'):
            out.append(parts)
    return out


def final_outputs(run_root):
    pdf = run_root / 'render/paper/build/main.pdf'
    return dict(pdf=pdf, ledger=run_root / 'results/ledger', tables=run_root / 'results',
                comparison=run_root / 'work/comparison', pdf_comparison=run_root / 'work/pdf_comparison')


def status(args):
    state = load_state(args)
    say(f'Work directory : {args.workdir}')
    say(f'Release        : {state.get("release_id", "not created yet")}')
    pid_file = args.workdir / 'run_all.pid'
    if pid_file.exists():
        try:
            pid = int(pid_file.read_text())
            os.kill(pid, 0)
            say(f'Background run : running (pid {pid}); log {args.workdir}/logs/run_all.log')
        except (OSError, ValueError):
            say('Background run : not running')
    wheel = 'verified' if wheelhouse_ok(args.wheelhouse) else 'not complete'
    ok, total = present_counts(args.raw_root, read_manifest_int())
    say(f'Wheelhouse     : {wheel}')
    say(f'Raw data       : {ok}/{total} files present with the right size (hash check: run with --download-only)')
    progress = pipeline_progress(args.run_root)
    if progress is None:
        say('Pipeline       : not submitted yet')
        return 0
    by_stage, failures = progress
    order = json.loads((HERE / 'pipeline/stages.json').read_text())['stage_order'] + ['prune']
    say('Pipeline stages (receipts / tasks):')
    finished = 0
    for stage in order:
        if stage not in by_stage:
            if stage != 'prune' or state.get('prune'):
                say(f'  not yet submitted {stage}')
            continue
        s = by_stage[stage]
        mark = 'done   ' if s['done'] >= s['total'] else ('partial' if s['done'] else 'waiting')
        finished += s['done'] >= s['total']
        say(f'  {mark} {stage:<18} {s["done"]:>5}/{s["total"]}')
    say(f'Stages finished: {finished}/{len(order) - (0 if state.get("prune") else 1)}')
    jobs = live_jobs()
    states = {}
    for _, _, st, _ in jobs:
        states[st] = states.get(st, 0) + 1
    say('Jobs in queue  : ' + (', '.join(f'{v} {k}' for k, v in sorted(states.items())) or 'none'))
    say(f'Failed tasks   : {len(failures)}' + (' -> ' + ', '.join(failures[:10]) if failures else ''))
    outputs = final_outputs(args.run_root)
    if outputs['pdf'].exists():
        say(f'Paper PDF      : {outputs["pdf"]}')
    return 1 if failures else 0


# ----------------------------------------------------------------------------- finish

def wait_and_report(args, cfg):
    say('== Step 4: wait for the jobs and report')
    while True:
        progress = pipeline_progress(args.run_root)
        if progress is None:
            raise SystemExit('No submission record found; the launcher did not submit anything.')
        by_stage, failures = progress
        total = sum(s['total'] for s in by_stage.values())
        done = sum(s['done'] for s in by_stage.values())
        jobs = live_jobs()
        running = [j for j in jobs if j[2] in ('RUNNING', 'PENDING', 'COMPLETING', 'CONFIGURING')]
        say(f'[{time.strftime("%H:%M:%S")}] receipts {done}/{total}, queued/running jobs {len(running)}, failed tasks {len(failures)}')
        if done >= total:
            break
        if failures and not any(j[2] == 'RUNNING' for j in jobs):
            say('Failed tasks (see work/failures and work/logs under the run root):')
            for f in failures[:20]:
                say('  ' + f)
            say('Fix the cause and rerun the same command; completed work is kept.')
            raise SystemExit(1)
        if not jobs and done < total:
            time.sleep(30)
            if not live_jobs():
                say('No jobs remain in the queue but receipts are incomplete. Run the same command again to resubmit what is missing.')
                raise SystemExit(1)
        time.sleep(args.poll_seconds)
    report(args)


def report(args):
    outputs = final_outputs(args.run_root)
    out = args.workdir / 'output'
    out.mkdir(parents=True, exist_ok=True)
    say('')
    say('Finished.' if outputs['pdf'].exists() else 'The submitted stages are complete; this was a partial run, so there is no paper PDF.')
    if outputs['pdf'].exists():
        shutil.copyfile(outputs['pdf'], out / 'main.pdf')
        say(f'  Paper PDF        : {outputs["pdf"]}  (copy: {out / "main.pdf"})')
    else:
        say(f'  Paper PDF        : not found at {outputs["pdf"]}')
    for label, key in (('Ledger', 'ledger'), ('Result tables', 'tables'),
                       ('Comparison', 'comparison'), ('PDF comparison', 'pdf_comparison')):
        say(f'  {label:<17}: {outputs[key]}')
    for path in sorted(outputs['comparison'].glob('*summary*'))[:5] if outputs['comparison'].is_dir() else []:
        say(f'  comparison summary: {path}')


# ----------------------------------------------------------------------------- main

def detach(args):
    args.workdir.mkdir(parents=True, exist_ok=True)
    pid_file = args.workdir / 'run_all.pid'
    if pid_file.exists():
        try:
            os.kill(int(pid_file.read_text()), 0)
            raise SystemExit(f'A background run is already active (pid {pid_file.read_text().strip()}). '
                             f'Check it with: bash replication/run_all.sh --workdir {args.workdir} --status')
        except (OSError, ValueError):
            pass
    (args.workdir / 'logs').mkdir(exist_ok=True)
    log = args.workdir / 'logs' / 'run_all.log'
    argv = [a for a in sys.argv[1:] if a != '--detach']
    with open(log, 'ab') as stream:
        child = subprocess.Popen([sys.executable, str(Path(__file__).resolve())] + argv, stdout=stream,
                                 stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
    pid_file.write_text(str(child.pid))
    say(f'Started in the background (pid {child.pid}). You can log out.')
    say(f'  log   : {log}')
    say(f'  status: bash {HERE / "run_all.sh"} --workdir {args.workdir} --status')
    return 0


def main(argv=None):
    args = parse(sys.argv[1:] if argv is None else argv)
    cfg = settings()
    if args.status:
        return status(args)
    if args.detach and not args.dry_run:
        return detach(args)
    if not args.dry_run:
        args.workdir.mkdir(parents=True, exist_ok=True)
        lock = open(args.workdir / '.run_all.lock', 'w')
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit('Another run_all process is using this work directory.')
    say(f'fin516 one-command run on {socket.gethostname()}; work directory {args.workdir}')
    start = STEPS.index(args.from_stage)
    todo = STEPS[start:STEPS.index(args.to_stage) + 1]
    if args.skip_download:
        say('  (--skip-download: nothing is fetched; files must already verify)')
    preflight(args, cfg, todo)
    if 'wheelhouse' in todo:
        wheelhouse_step(args, cfg)
    if 'data' in todo:
        data_step(args, cfg)
    if args.download_only:
        say('Download-only: stopping before the pipeline.')
        return 0
    if 'pipeline' in todo:
        pipeline_step(args, cfg)
    if args.dry_run:
        say('== Step 4 (plan): wait for the jobs, then print the PDF, ledger, tables and comparison locations')
        return 0
    if 'finish' not in todo:
        return 0
    if args.no_wait:
        say(f'Submitted. Check progress with: bash {HERE / "run_all.sh"} --workdir {args.workdir} --status')
        return 0
    wait_and_report(args, cfg)
    return 0


if __name__ == '__main__':
    sys.exit(main())
