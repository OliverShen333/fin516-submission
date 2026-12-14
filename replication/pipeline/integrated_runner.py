"""Integrate explicit owner task graphs into Slurm arrays and singleton nodes."""
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time
import hashlib
import fcntl
import re
from adapters import records, levels
from receipt_outputs import is_staging, recorded_versions
import aside
import source_binding
import source_scope
import layout_links
import import_resolution
import path_preflight

P = Path(__file__).resolve().parents[1]

# Launcher-only infrastructure is excluded from the production-source hash that
# receipts bind. Numerical code, the protocol, task.py and every other module that
# a task executes or imports stay hashed. The launcher only builds and submits
# jobs, and the tests never run inside a production task, so changing either
# cannot change a result and must not invalidate completed receipts.
LAUNCHER_ONLY_FILES = frozenset({'pipeline/integrated_runner.py', 'pipeline/rebalance_throttles.py'})
LAUNCHER_ONLY_PREFIXES = ('tests/',)


def launcher_only(relative):
    return relative in LAUNCHER_ONLY_FILES or relative.startswith(LAUNCHER_ONLY_PREFIXES)


def production_source(package=P):
    """Hash every Python file below the package except launcher-only infrastructure."""
    return {str(p.relative_to(package)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(package.rglob('*.py'))
            if '__pycache__' not in p.parts and not launcher_only(str(p.relative_to(package)))}


def staging_file(relative):
    """Atomic-write staging files are not products (shared rule: receipt_outputs.is_staging)."""
    return is_staging(relative)


def recorded_production_source(recorded):
    """Drop launcher-only files from a receipt's stored hash map (older receipts include them)."""
    return {k: v for k, v in recorded.items() if not launcher_only(k)}


LIVE_STATES = frozenset({'PENDING', 'RUNNING', 'SUSPENDED', 'CONFIGURING', 'COMPLETING', 'REQUEUED',
                         'REQUEUE_HOLD', 'REQUEUE_FED', 'RESIZING', 'SIGNALING', 'STAGE_OUT', 'STOPPED',
                         'RESV_DEL_HOLD', 'SPECIAL_EXIT'})
FAILED_STATES = frozenset({'FAILED', 'CANCELLED', 'TIMEOUT', 'OUT_OF_MEMORY', 'NODE_FAIL', 'BOOT_FAIL',
                           'DEADLINE', 'PREEMPTED', 'REVOKED'})


def _states(text):
    return [line.split()[0].rstrip('+') for line in text.splitlines() if line.strip()]


def scheduler_view(job, where):
    """(queued, accounted): the states squeue and sacct report for a job. Raises when neither can be asked."""
    queue = subprocess.run(['squeue', '-h', '-j', str(job), '-o', '%T'], text=True, capture_output=True)
    if queue.returncode and 'Invalid job id' not in queue.stderr:
        raise RuntimeError(f'squeue failed for {where}: {queue.stderr.strip()}')
    queued = _states(queue.stdout) if not queue.returncode else []
    account = subprocess.run(['sacct', '-X', '-n', '-P', '-j', str(job), '-o', 'State'], text=True, capture_output=True)
    if account.returncode and not queued:
        raise RuntimeError(f'sacct failed for {where}: {account.stderr.strip()}')
    accounted = _states(account.stdout) if not account.returncode else []
    return queued, accounted


def resolve_dependency(consumer, stage, node, job, receipts_problem):
    """THE decision about one dependency node. Returns 'live' (keep afterok on job) or 'satisfied' (drop it).

    Order, the only place where it is decided:
      (a) the job is live in squeue (PENDING, RUNNING, SUSPENDED, COMPLETING, CONFIGURING, ...): keep afterok;
          a job that is live but already has a failed task in the accounting stops here (afterok could never fire);
      (b) else every receipt of the node is valid for this launch: satisfied (Slurm may have purged the job);
      (c) else sacct reports FAILED, CANCELLED, TIMEOUT, OUT_OF_MEMORY, NODE_FAIL ...: stop, naming node, job and state;
      (d) else (unknown job or missing receipts): stop.
    receipts_problem(node, job) returns None when the receipts of that one node are valid and a reason text otherwise;
    it raises for a receipt that exists but contradicts the plan. The consumer never verifies a whole stage.
    """
    where = f'dependency job {job} (stage {stage}) of {consumer}'
    queued, accounted = scheduler_view(job, where)
    failed = sorted(set(queued + accounted) & FAILED_STATES)
    if set(queued) & LIVE_STATES:
        if failed:
            raise RuntimeError(f'{where} ended in {",".join(failed)} (node {node}); the dependency cannot be satisfied')
        return 'live'
    problem = receipts_problem(node, job)
    if problem is None:
        return 'satisfied'
    if failed:
        raise RuntimeError(f'{where} ended in {",".join(failed)} (node {node}); the dependency cannot be satisfied')
    if set(accounted) & LIVE_STATES:
        return 'live'
    if not queued and not accounted:
        raise RuntimeError(f'{where} is unknown to squeue and sacct and its receipts are not valid for {node} ({problem}); refusing to guess')
    state = ','.join(sorted(set(accounted or queued)))
    raise RuntimeError(f'Dependency stage {stage} finished but its receipts are missing for {node} ({problem}; job {job}, state {state}, '
                       f'needed by {consumer}); refusing to omit the dependency')


def resolve_dependencies(consumer, candidates, receipts_problem, satisfied=None):
    """Resolve every (stage, node, job) candidate of one consumer; returns the job ids that keep afterok.

    `satisfied` is an optional set of (node, job) already found satisfied (receipts valid, job not live: a
    permanent condition), which saves repeated scheduler queries on later passes.
    """
    kept = []
    for stage, node, job in candidates:
        if satisfied is not None and (node, job) in satisfied:
            continue
        if resolve_dependency(consumer, stage, node, job, receipts_problem) == 'live':
            if job not in kept:
                kept.append(job)
        elif satisfied is not None:
            satisfied.add((node, job))
    return kept


DEFAULT_MAX_DEPENDENCIES = 40
_DEPENDENCY_ID = re.compile(r'(?:^|[,:?])(\d+)(?:_[^(,:]*)?\(')


def scheduler_dependencies(job):
    """The jobs the scheduler still lists as unfulfilled dependencies of `job` (squeue %E); empty when none or unknown.

    Used only to shorten a dependency list: a failed lookup never adds or removes a dependency.
    """
    queue = subprocess.run(['squeue', '-h', '-j', str(job), '-o', '%E'], text=True, capture_output=True)
    if queue.returncode:
        return set()
    return {m for m in _DEPENDENCY_ID.findall(queue.stdout.replace('\n', ','))}


class DependencyClosure:
    """Transitive dependencies of jobs, from what is certain: jobs submitted by this launch (their full recorded
    dependency list, which the submitted shorter list implies) and, for any other job, the scheduler's own list."""

    def __init__(self, ask=scheduler_dependencies, limit=2000):
        self.known = {}          # job -> set of jobs it (transitively) waits for, recorded at submission
        self.ask, self.limit, self.memo, self.asked = ask, limit, {}, {}

    def record(self, job, waits_for):
        self.known[str(job)] = {str(j) for j in waits_for}
        self.memo.clear()

    def of(self, job, _path=()):
        job = str(job)
        if job in self.memo:
            return self.memo[job]
        if job in self.known:
            direct = self.known[job]
        else:
            # A dependency the scheduler once listed and has since fulfilled still implies a finished job, so one
            # answer per job is enough for the whole launch.
            if job not in self.asked:
                self.asked[job] = set(self.ask(job))
            direct = self.asked[job]
        result = set(direct)
        if len(self.memo) < self.limit:
            for d in sorted(direct):
                if d not in _path and d != job:
                    result |= self.of(d, _path + (job,))
        result.discard(job)
        self.memo[job] = result
        return result


def reduce_dependencies(jobs, closure):
    """Transitive reduction of one dependency list: keep only the jobs no other job of the list already waits for.

    afterok semantics are unchanged: a job kept for afterok can start only after everything it waits for succeeded,
    so every dropped job is still required to have succeeded. Order of the kept jobs is preserved.
    """
    jobs = list(dict.fromkeys(str(j) for j in jobs))
    implied = set()
    for job in jobs:
        implied |= closure.of(job)
    return [j for j in jobs if j not in implied]


def join_dependencies(jobs, limit, submit_join):
    """Cap a dependency list at `limit` entries: surplus jobs are collected by trivial join jobs that wait for
    at most `limit` jobs each (afterok, same semantics). `submit_join(chunk)` returns the join job id."""
    jobs = list(jobs)
    while len(jobs) > limit:
        jobs = [submit_join(jobs[i:i+limit]) for i in range(0, len(jobs), limit)]
    return jobs


LIVE_JOB_STATES = {'PENDING', 'RUNNING', 'SUSPENDED', 'COMPLETING', 'CONFIGURING', 'REQUEUED', 'RESIZING'}


def relink_blockers(jobindex):
    """Live jobs of this run (job_index.json) that a relink of research_layout could break.

    A running job of the previous release reaches its code through the old links inside a sandbox
    that binds only the old checkout; repointing them makes its imports dangle.
    Returns [(node, job id, state)]. A failed squeue is an error: the launcher will not guess.
    """
    ids = {v['job_id']: k for k, v in jobindex.items()}
    queued = subprocess.run(['squeue', '-h', '-u', os.environ.get('USER', ''), '--format=%A %T'], text=True, capture_output=True)
    if queued.returncode:
        raise RuntimeError('squeue failed while checking for live jobs before the relink: '+queued.stderr.strip())
    found = []
    for line in queued.stdout.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0] in ids and parts[1] in LIVE_JOB_STATES:
            found.append((ids[parts[0]], parts[0], parts[1]))
    return sorted(found)


def relink_blocked_message(blockers):
    names = ', '.join(f'{node} (job {job}, {state})' for node, job, state in blockers)
    return ('Refusing to refresh the research_layout links while jobs of this run are live: '+names+
            '. They still import through the links of the previous release; repointing would make them fail. '
            'Wait for them to finish, then resume again (nothing was changed). To go ahead sooner, cancel only those jobs '
            f'(scancel {" ".join(job for _, job, _ in blockers)}) and resume; the launcher never cancels jobs itself.')


def serial_record(stage, months):
    """Reconstruct the pre-split command for receipt verification on resume."""
    if stage in ('T', 'O'):
        modes = ['trading'] if stage == 'T' else ['oos-core', 'oos-tables']
        selected = [m for m in months if ('2021-01' <= m < '2026' if stage == 'T' else m >= '2026')]
        return dict(id='0', commands=[['code/04_trading/run_stage.py', mode, '--months', *selected]
                                      for mode in modes], requires_2026=stage == 'O')
    script = 'code/01_data/run_stage.py' if stage == 'F' else 'code/driver_v8/pipeline.py'
    selected = months if stage == 'F' else [m for m in months if '2021-01' <= m < '2026']
    return dict(id='0', commands=[[script]], payload=dict(stage=stage, months=selected, smoke=False))


def plan_groups(tasks, size, parallel):
    """Split a stage's tasks into dependency levels, then into chunks of at most `size`.

    Returns (groups, predecessors). The grouping is identical for parallel and chained
    stages, so node names and receipt keys do not depend on the group mode. predecessors[i]
    lists the groups that group i must wait for inside its stage: the groups holding the
    tasks it declares in `depends` (parallel), or the previous group (chained).
    """
    groups = [level[k:k+size] for level in levels(tasks) for k in range(0, len(level), size)]
    owner = {t['id']: index for index, group in enumerate(groups) for t in group}
    if not parallel:
        return groups, [[index-1] if index else [] for index in range(len(groups))]
    return groups, [sorted({owner[d] for t in group for d in t.get('depends', [])} - {index})
                    for index, group in enumerate(groups)]


def array_throttles(nodes, max_cpus, max_jobs, max_running=None):
    """Per-array ArrayTaskThrottle (%N) from the global caps; see FULL_RUN.md.

    nodes: list of dict(tasks, cpus, deps=[indexes of nodes it waits for], state in
    {'new','active','complete'}, running=<tasks an already active array may run>,
    chain=<optional key shared by active arrays that Slurm already holds in one dependency chain>).
    Two arrays can run together only if neither is a (transitive) dependency of the other,
    so any set of simultaneously running arrays is an antichain of the node graph. A new
    array i with n_i tasks of c_i CPUs gets its proportional share of the caps among every
    new array that is not comparable with it:
        tasks <= floor(max_jobs_left * n_i / sum n_k)   and   tasks <= floor(max_cpus_left * n_i / sum n_k*c_k)
    where *_left removes what incomparable already-active arrays may still use. Because every
    member of an antichain A has A inside its own comparable-free set, the shares of A add up to
    at most the cap; the floor of one task per array is the only possible excess.
    """
    count = len(nodes)
    below = [0]*count
    for i, node in enumerate(nodes):
        for j in node['deps']:
            below[i] |= below[j] | (1 << j)
    above = [0]*count
    for i in range(count):
        mask = below[i]
        j = 0
        while mask:
            if mask & 1:
                above[j] |= 1 << i
            mask >>= 1
            j += 1
    # Greedy chain cover of the poset: members of one chain are pairwise comparable, so an
    # antichain holds at most one member of each chain and the heaviest member bounds it.
    chain_of, tails = {}, []
    for i, node in enumerate(nodes):
        if node['state'] == 'complete':
            continue
        for c, tail in enumerate(tails):
            if below[i] >> tail & 1:
                tails[c] = tail = i
                chain_of[i] = c
                break
        else:
            chain_of[i] = len(tails)
            tails.append(i)
    result = {}
    for i, node in enumerate(nodes):
        if node['state'] != 'new':
            continue
        related = below[i] | above[i] | (1 << i)
        heaviest = {}
        busy = {}
        for k, other in enumerate(nodes):
            if related >> k & 1 or other['state'] == 'complete':
                continue
            if other['state'] == 'new':
                use = (other['tasks'], other['tasks']*other['cpus'])
                c = chain_of[k]
                heaviest[c] = (max(heaviest[c][0], use[0]), max(heaviest[c][1], use[1])) if c in heaviest else use
            else:
                # Active arrays of one chain (key) never run together: only the largest counts.
                key = other.get('chain') or k
                use = (other['running'], other['running']*other['cpus'])
                busy[key] = (max(busy[key][0], use[0]), max(busy[key][1], use[1])) if key in busy else use
        jobs_left = max_jobs - sum(b[0] for b in busy.values())
        cpus_left = max_cpus - sum(b[1] for b in busy.values())
        jobs_all = node['tasks'] + sum(h[0] for h in heaviest.values())
        cpus_all = node['tasks']*node['cpus'] + sum(h[1] for h in heaviest.values())
        share = min(node['tasks'], max(jobs_left, 0)*node['tasks']//jobs_all,
                    max(cpus_left, 0)*node['tasks']//cpus_all)
        share = max(1, share)
        result[i] = min(share, max_running) if max_running else share
    return result


def write_json(path, value):
    tmp = path.with_name('.'+path.name+'.'+str(os.getpid())+'.tmp')
    tmp.write_text(json.dumps(value, indent=2)+'\n')
    tmp.replace(path)


def configure_rebalancer(root, args, has_arrays):
    work = root / 'work'
    config = work / 'rebalance.json'
    if not has_arrays and not config.exists():
        return
    write_json(config, dict(enabled=args.rebalance, max_jobs=args.max_concurrent_jobs,
                            max_cpus=args.max_concurrent_cpus, max_per_array=args.max_running,
                            reserve_jobs=min(2, args.max_concurrent_jobs - 1)))
    if args.rebalance and has_arrays:
        try:
            log = work / 'rebalance.log'
            with log.open('a') as errors:
                subprocess.Popen([sys.executable, str(P / 'pipeline/rebalance_throttles.py'),
                                  '--run-root', str(root), '--log', str(log)],
                                 stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                 stderr=errors, start_new_session=True)
        except OSError as error:
            print(f'Could not start the background rebalancer: {error}', file=sys.stderr, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--rebalance', action=argparse.BooleanOptionalAction, default=True,
                    help='Adjust this run\'s Slurm array throttles in the background (default: on)')
    ap.add_argument('--run-root', type=Path, required=True)
    ap.add_argument('--raw-root', type=Path)
    ap.add_argument('--input-data', type=Path)
    ap.add_argument('--through')
    ap.add_argument('--only')
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--prune', action='store_true',
                    help='After the final comparison completes, delete receipt-verified generated data even if cells differ')
    ap.add_argument('--partition', default=os.environ.get('FIN516_PARTITION', ''))
    ap.add_argument('--qos', default=os.environ.get('FIN516_QOS', ''))
    ap.add_argument('--account', default=os.environ.get('FIN516_ACCOUNT', ''))
    ap.add_argument('--max-running', type=int, default=None,
                    help='Optional hard ceiling on each array (%%N); default: derived from the concurrency caps')
    ap.add_argument('--max-array-tasks', type=int, default=8,
                    help='Tasks per submitted group. Stages already started in a resumed run keep their recorded size')
    ap.add_argument('--group-mode', choices=['parallel', 'chain'], default='parallel',
                    help='parallel: groups of a stage wait only for their declared predecessors; chain: each group waits for the previous one')
    ap.add_argument('--chain-stages', default='',
                    help='Comma-separated stages forced to chain their groups even in parallel mode')
    ap.add_argument('--max-concurrent-cpus', type=int, default=80,
                    help='Launcher-side cap on CPUs running at once across all arrays (short QOS: 80)')
    ap.add_argument('--max-concurrent-jobs', type=int, default=32,
                    help='Launcher-side cap on tasks running at once across all arrays (short QOS: 32)')
    ap.add_argument('--site-submit-limit', type=int, default=os.environ.get('FIN516_SITE_SUBMIT_LIMIT'),
                    help='Reject array groups larger than this site-specific submit limit')
    ap.add_argument('--submit-limit-wait-seconds', type=int, default=600,
                    help='Maximum wait per node when a recognized submit limit blocks sbatch')
    ap.add_argument('--max-task-cpus', type=int, help='Cap CPUs requested by an individual task')
    ap.add_argument('--max-task-memory-gib', type=int, help='Cap memory requested by an individual task')
    ap.add_argument('--max-task-minutes', type=int, help='Cap wall time requested by an individual task')
    ap.add_argument('--legacy-chunk-size', type=int, default=8,
                    help='Group size of started stages whose job_index entries predate recorded chunking')
    ap.add_argument('--rerun-stages', default='',
                    help='Comma-separated stages to rebuild after a fix: they and every downstream stage are marked stale and submitted again; nothing is deleted')
    ap.add_argument('--adopt-source-change', action='store_true',
                    help='Keep the receipts of completed stages whose numerical source drifted (and are not rebuilt); recorded in work/source_change_log.json')
    ap.add_argument('--source-change-reason', default='',
                    help='Required with --adopt-source-change: why the change cannot alter the existing results')
    ap.add_argument('--max-dependencies', type=int, default=DEFAULT_MAX_DEPENDENCIES,
                    help='Longest dependency list given to one sbatch (after transitive reduction); longer lists go through join jobs')
    ap.add_argument('--start-month', default='2020-01')
    ap.add_argument('--end-month', default='2026-11')
    args = ap.parse_args()
    root = args.run_root.expanduser().resolve()
    local_state = root / '.local-scheduler'
    if os.environ.get('FIN516_LOCAL_STATE') != str(local_state):
        local_state = None
    if args.resume and (root/'work/prune.json').exists():
        ap.error('This run has a pruning manifest; use a fresh run root')
    if not args.dry_run and root.exists() and not args.resume and any(path != local_state for path in root.iterdir()):
        ap.error('Run root must be empty unless --resume is specified')
    if not args.dry_run:
        (root/'work').mkdir(parents=True,exist_ok=True)
        launcher_lock=(root/'work/launcher.lock').open('a')
        try:fcntl.flock(launcher_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:ap.error('Another launcher owns this run root; inspect its process before resuming')
    raw = args.raw_root or os.environ.get('FIN516_RAW_DIR') or os.environ.get('FIN516_RAW_ROOT')
    raw = Path(raw).expanduser().resolve() if raw else None
    if not args.dry_run and not raw:
        ap.error('--raw-root or FIN516_RAW_DIR is required')
    months = []
    y, m = map(int, args.start_month.split('-'))
    end = tuple(map(int, args.end_month.split('-')))
    while (y, m) <= end:
        months.append(f'{y:04d}-{m:02d}')
        y, m = (y+1, 1) if m == 12 else (y, m+1)
    if args.smoke:
        months = [f'2020-{m:02d}' for m in range(1, 13)] + ['2021-01']
    if not months:
        ap.error('Empty month range')
    graph = json.loads((P/'pipeline/stages.json').read_text())
    order, stages = graph['stage_order'], graph['stages']
    selected = set(order)
    if args.through:
        if args.through not in stages:
            ap.error('Unknown --through stage')
        selected = set()
        def require(name):
            selected.add(name)
            for dep in stages[name]['depends']:
                if dep not in selected:
                    require(dep)
        require(args.through)
    if args.only:
        selected = set(args.only.split(','))
        if selected - stages.keys():
            ap.error('Unknown --only stage')
    if args.input_data and not args.smoke:
        ap.error('--input-data requires a labeled smoke')
    if args.input_data:
        selected -= {'R', 'D', 'DA', 'funding', 'E_features', 'E_catalogue', 'E_outcomes', 'F'}
    if args.prune:
        if 'comparison' not in selected:
            ap.error('--prune requires the final comparison stage')
        # The comparison task receipts completed reports regardless of their verdict.
        # The usual afterok dependency still excludes incomplete or failed comparisons.
        order.append('prune')
        stages['prune'] = dict(depends=['comparison'], parents=['work:prune.json'],
                              resources=dict(cpus=1, mem='2G', time='01:00:00'))
        selected.add('prune')
    env = os.environ.copy()
    interpreter = os.path.abspath(env.get('FIN516_VENV_PYTHON') or sys.executable)
    env.update(FIN516_MODE='rerun', FIN516_RUN_ROOT=str(root), FIN516_DATA_DIR=str(root/'data'),
               FIN516_WORK_DIR=str(root/'work'), FIN516_RESULTS_DIR=str(root/'results'),
               FIN516_PAPER_DIR=str(root/'paper'), FIN516_RAW_DIR=str(raw or ''), FIN516_RAW_ROOT=str(raw or ''),
               FIN516_PACKAGE_DIR=str(P), FIN516_PYTHON=interpreter,
               FIN516_PROTOCOL=str(P/'pipeline/protocol.json'), FIN516_SMOKE=str(int(args.smoke)),
               PYTHONNOUSERSITE='1', PYTHONDONTWRITEBYTECODE='1')
    if args.smoke:
        env['FIN516_TARGET_END_MONTH'] = months[-1]
    if args.input_data:
        env['FIN516_INPUT_DATA'] = str(args.input_data.resolve())
    if min(args.max_array_tasks, args.max_concurrent_cpus, args.max_concurrent_jobs, args.legacy_chunk_size) < 1:
        ap.error('--max-array-tasks, --legacy-chunk-size and the concurrency caps must be positive')
    if args.site_submit_limit is not None:
        if args.site_submit_limit < 1:
            ap.error('--site-submit-limit must be positive')
        if args.max_array_tasks > args.site_submit_limit:
            ap.error('--max-array-tasks exceeds the site submit limit')
    if args.submit_limit_wait_seconds < 0:
        ap.error('--submit-limit-wait-seconds must be nonnegative')
    if any(cap is not None and cap < 1 for cap in
           (args.max_task_cpus, args.max_task_memory_gib, args.max_task_minutes)):
        ap.error('Individual resource caps must be positive')
    if args.max_running is not None and args.max_running < 1:
        ap.error('--max-running must be positive')
    chained_stages = {x for x in args.chain_stages.split(',') if x}
    if chained_stages - stages.keys():
        ap.error('Unknown --chain-stages stage')
    rerun_stages = {x for x in args.rerun_stages.split(',') if x}
    if rerun_stages - stages.keys():
        ap.error('Unknown --rerun-stages stage: '+', '.join(sorted(rerun_stages - stages.keys())))
    if rerun_stages - selected:
        ap.error('--rerun-stages names stages outside this launch: '+', '.join(sorted(rerun_stages - selected)))
    if (rerun_stages or args.adopt_source_change) and not args.resume:
        ap.error('--rerun-stages and --adopt-source-change apply to --resume')
    if args.adopt_source_change and not args.source_change_reason.strip():
        ap.error('--adopt-source-change requires --source-change-reason')
    plan = []
    indexfile=root/'work/job_index.json'
    jobindex=json.loads(indexfile.read_text()) if indexfile.exists() else {}
    if args.dry_run and not args.resume:
        active=set()
    else:
        queued=subprocess.run(['squeue','-h','-u',os.environ.get('USER',''),'--format=%A'],text=True,capture_output=True)
        if queued.returncode and not args.dry_run:
            raise RuntimeError('squeue failed: '+queued.stderr.strip())
        active=set(queued.stdout.split()) if not queued.returncode else set()

    if args.resume and active and not args.dry_run:
        pending_queue = subprocess.run(['squeue', '-h', '-u', os.environ.get('USER', ''),
                                        '-t', 'PENDING', '-o', '%A|%r'], text=True, capture_output=True)
        if pending_queue.returncode:
            raise RuntimeError('squeue failed: '+pending_queue.stderr.strip())
        impossible = {line.split('|', 1)[0] for line in pending_queue.stdout.splitlines()
                      if line.endswith('|DependencyNeverSatisfied')}
        blocked = [(node, entry['job_id']) for node, entry in jobindex.items()
                   if str(entry['job_id']) in impossible]
        if blocked:
            raise RuntimeError('Cancel these jobs before resuming: '+', '.join(
                f'{node} job {job} (DependencyNeverSatisfied)' for node, job in blocked))

    # Source binding: numerical drift per completed stage, stale stages, infrastructure log.
    if args.smoke:
        binding = None
    else:
        binding = source_binding.analyze(P, root, stages, selected, rerun_stages, args.adopt_source_change, args.source_change_reason)
        print('source-binding: '+json.dumps(source_binding.summary(binding), sort_keys=True), file=sys.stderr, flush=True)
        for stage, count in sorted(binding['older'].items()):
            print(f'source-binding: stage {stage}: {count} older-format receipt(s) (whole-tree source hash) accepted; numerical files compared per file', file=sys.stderr, flush=True)
        if binding['blocked']:
            raise RuntimeError(source_binding.blocked_message(binding))
        if binding['stale']:
            running = [(k, v['job_id']) for k, v in jobindex.items() if k.split('.')[0] in binding['stale'] and v['job_id'] in active]
            if running:
                raise RuntimeError('Stale stage(s) still have active jobs; cancel or wait for them (the launcher never cancels): '+', '.join(f'{k}={j}' for k, j in running))
            print('source-binding: stale stages to submit again: '+', '.join(sorted(binding['stale'])), file=sys.stderr, flush=True)
        if not args.dry_run:
            source_binding.record(root, binding, os.environ.get('USER', ''))

    if args.resume:
        # Links created by init point into the release checkout of that moment; follow this checkout after verifying the numerical files.
        relink = layout_links.plan(root, P)
        if relink['changes'] or relink['errors']:
            print('layout-links: '+json.dumps(layout_links.summary(relink), sort_keys=True), file=sys.stderr, flush=True)
        if relink['errors']:
            raise RuntimeError(layout_links.refusal_message(relink))
        if relink['changes']:
            blockers = relink_blockers(jobindex)
            if blockers and not args.dry_run:
                raise RuntimeError(relink_blocked_message(blockers))
            if blockers:
                print('layout-links: WARNING a real resume would refuse the refresh now: '+relink_blocked_message(blockers), file=sys.stderr, flush=True)
        if relink['changes'] and not args.dry_run:
            print('layout-links: refreshed '+str(len(relink['changes']))+' link(s); journal '+str(layout_links.apply(root, relink, os.environ.get('USER', ''))), file=sys.stderr, flush=True)

    def stage_entries(stage):
        return {k:v for k,v in jobindex.items() if k.startswith(stage+'.')}

    def prior_jobs(stage):
        """Active jobs recorded for a stage in an earlier launch, in group order."""
        return [(k,v['job_id']) for k,v in sorted(stage_entries(stage).items(), key=lambda kv:int(kv[0].split('.')[1]))
                if v['job_id'] in active]

    stage_groups = {}
    version_cache = {}

    def stage_versions(stage):
        """Every recorded version of every output of a stage (a shared file that a later task rewrote has several)."""
        files = sorted((root/'work/receipts').glob(stage+'.*.json'))
        key = tuple((p.name, p.stat().st_mtime_ns) for p in files)
        if version_cache.get(stage, (None,))[0] != key:
            version_cache[stage] = (key, recorded_versions(files))
        return version_cache[stage][1]

    numerical_cache, stage_hash_cache = {}, {}

    def current_stage_hash(stage):
        """The numerical hash a receipt written by this launch's tasks must carry for the stage."""
        if stage not in stage_hash_cache:
            stage_hash_cache[stage] = source_scope.numerical_source(stage, P, numerical_cache)['sha256']
        return stage_hash_cache[stage]

    verified_outputs = {}
    requirements_sha256 = aside.digest(P/'requirements.txt')

    def check_receipt_content(node, task, receipt, verify_hashes=False):
        previous = json.loads(receipt.read_text())
        if task is not None and (previous['task']['commands'] != task['commands'] or previous['task'].get('payload') != task.get('payload')):
            raise RuntimeError('Receipt command changed; use a fresh run root: '+node)
        if previous['protocol_sha256'] != hashlib.sha256((P/'pipeline/protocol.json').read_bytes()).hexdigest() or previous['lock_sha256'] != hashlib.sha256((P/'requirements.lock').read_bytes()).hexdigest():
            raise RuntimeError('Receipt protocol or environment lock changed: '+node)
        if previous.get('requirements_sha256', requirements_sha256) != requirements_sha256:
            raise RuntimeError('Receipt requirements.txt changed: '+node)
        if verify_hashes and node.startswith('environment.'):
            recorded = previous.get('configuration', {}).get('FIN516_PYTHON')
            if recorded and (recorded != interpreter or not os.access(interpreter, os.X_OK)):
                raise RuntimeError('The recorded environment interpreter changed or is no longer executable')
        for rel, output in previous['outputs'].items():
            if staging_file(rel):
                continue
            path = root/rel
            if not path.is_file():
                raise RuntimeError('Receipt output changed; use a fresh run root: '+rel)
            if task is not None and path.stat().st_size != output['bytes'] and path.stat().st_size not in {e['bytes'] for e in stage_versions(node.split('.')[0]).get(rel, [])}:
                raise RuntimeError('Receipt output changed; use a fresh run root: '+rel)
            if verify_hashes:
                stat = path.stat()
                key = (path, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
                if key not in verified_outputs:
                    verified_outputs[key] = aside.digest(path)
                versions = stage_versions(node.split('.')[0]).get(rel, [])
                if verified_outputs[key] not in {entry['sha256'] for entry in [output, *versions]}:
                    raise RuntimeError('Receipt output SHA256 changed; use a fresh run root: '+rel)
        return previous

    def receipts_complete(node, group):
        """Resume rule for an OLD receipt: True when every task receipt of the node exists and matches; raise when one is stale."""
        receipts = [root/'work/receipts'/(node+'.'+t['id'].replace('/', '_')+'.json') for t in group]
        if not all(p.is_file() for p in receipts):
            return False
        for task, receipt in zip(group, receipts):
            check_receipt_content(node, task, receipt)
        return True

    retained = {}

    def pending_indices(node, group):
        """Keep array indices stable even when only part of a node needs work."""
        pending = []
        for index, task in enumerate(group):
            receipt = root/'work/receipts'/(node+'.'+task['id'].replace('/', '_')+'.json')
            if not receipt.is_file():
                pending.append(index)
                continue
            previous = check_receipt_content(node, task, receipt, verify_hashes=True)
            if previous.get('status', 'succeeded') != 'succeeded':
                raise RuntimeError('Unsuccessful receipt: '+receipt.name)
            retained[receipt] = hashlib.sha256(json.dumps(previous, sort_keys=True).encode()).digest()
        return pending

    def recorded_receipts_complete(node):
        """Receipt check for a node of a stage outside this plan: the recorded task count must be present and intact."""
        files = sorted((root/'work/receipts').glob(node+'.*.json'))
        entry = jobindex.get(node)
        if not entry or len(files) != entry['tasks']:
            return False
        for path in files:
            check_receipt_content(node, None, path)
        return True

    def fresh_receipts_problem(node, group, job):
        """Require unchanged retained receipts and fresh receipts for every submitted index."""
        stage = node.split('.')[0]
        expected = current_stage_hash(stage)
        for task in group:
            receipt = root/'work/receipts'/(node+'.'+task['id'].replace('/', '_')+'.json')
            if not receipt.is_file():
                return f'no receipt for task {task["id"]}'
            previous = check_receipt_content(node, task, receipt)
            if receipt in retained:
                if hashlib.sha256(json.dumps(previous, sort_keys=True).encode()).digest() != retained[receipt]:
                    return f'retained receipt changed for task {task["id"]}'
                continue
            if previous.get('status', 'succeeded') != 'succeeded':
                return f'receipt of task {task["id"]} has status {previous["status"]}'
            recorded = (previous.get('numerical_source') or {}).get('sha256')
            if recorded != expected:
                return f'receipt of task {task["id"]} carries numerical hash {str(recorded)[:12]}, this launch binds {expected[:12]} for stage {stage}'
            if str(job) not in {str(previous.get('job_id')), str(previous.get('array_job_id'))}:
                return f'receipt of task {task["id"]} was written by job {previous.get("job_id")}, not by job {job} submitted for {node}'
        return None

    submitted_here = {}  # node -> job id the launcher submitted in this launch (the receipts of these nodes must be fresh)

    def receipts_problem(node, job):
        """The receipts of ONE dependency node: None when valid for this launch, else the reason."""
        in_plan = dict(stage_groups.get(node.split('.')[0], []))
        if submitted_here.get(node) == job:
            return fresh_receipts_problem(node, in_plan[node], job)
        # A node reused from an earlier launch: the resume rules decide.
        complete = receipts_complete(node, in_plan[node]) if node in in_plan else recorded_receipts_complete(node)
        return None if complete else 'receipts of the node are missing'

    # Pass 1: plan every group, reusing the recorded chunking of stages that were already started.
    nodes, node_of, stage_nodes = [], {}, {}
    index_updates = {}
    for name in order:
        if name not in selected:
            continue
        spec = dict(stages[name])
        if args.smoke and name in ['Q1','MD']:
            spec['depends']=['F','M','T'] if name=='Q1' else ['F','M']
        tasks = ([dict(id='0', internal=name, commands=[])] if name in ['init', 'environment'] else
                 [dict(id='0', commands=[['pipeline/prune.py', '--run-root', str(root)]])] if name == 'prune' else
                 records(name, months, args.smoke))
        if name == 'init':
            # Initialization owns directories, not the mutable Slurm logs and
            # task files subsequently created beneath those directories.
            tasks[0]['outputs'] = ['work:input_data.json'] if args.input_data else []
        entries = stage_entries(name) if args.resume else {}
        # Keep an active or completed serial plan intact. The source check
        # above still requires adoption for a legacy numerical hash.
        if (name in ('F', 'H4', 'H8', 'H9', 'C', 'T', 'O') and not args.smoke
                and name not in binding['stale'] and set(entries) == {name+'.0'}):
            old = entries[name+'.0']
            completed = (root/'work/receipts'/(name+'.0.0.json')).is_file()
            if old['tasks'] == 1 and (completed or (
                    old['job_id'] in active and old.get('chunk', 8) > 1 and name != 'O')):
                tasks = [serial_record(name, months)]
        recorded = {v['chunk'] for v in entries.values() if 'chunk' in v}
        if len(recorded) > 1:
            raise RuntimeError(f'Stage {name} has inconsistent recorded chunk sizes {sorted(recorded)}')
        if recorded:
            size, source = recorded.pop(), 'recorded'
        elif entries:
            size, source = args.legacy_chunk_size, 'legacy'
        else:
            size, source = args.max_array_tasks, 'new'
        parallel = args.group_mode == 'parallel' and name not in chained_stages
        groups, predecessors = plan_groups(tasks, size, parallel)
        for node, entry in entries.items():
            position = int(node.split('.')[1])
            if position >= len(groups) or entry['tasks'] != len(groups[position]):
                # Source binding above has already rejected active stale jobs.
                # A cancelled, never-completed plan can change shape on explicit
                # rerun. Preserve the recorded chunk size and all completed plans.
                if (binding and name in rerun_stages and
                        not any((root/'work/receipts').glob(name+'.*.json'))):
                    jobindex.pop(node)
                    continue
                raise RuntimeError(f'Recorded chunking of {node} does not match the task list at chunk size {size}; '
                                   'pass the original --legacy-chunk-size or use a fresh run root')
            if 'chunk' not in entry:
                index_updates[node] = size  # written by the old launcher: always chained
        external_stages = [d for d in spec['depends']]
        stage_groups[name] = [(f'{name}.{index}', group) for index, group in enumerate(groups)]
        stage_nodes[name] = []
        for index, group in enumerate(groups):
            node = f'{name}.{index}'
            resources = dict(spec.get('resources', dict(cpus=1, mem='8G', time='01:00:00')))
            if all(t.get('resources') for t in group):
                seconds=max(t['resources'].get('time_seconds',3600) for t in group)
                resources=dict(cpus=1,mem='1G',time=f'{seconds//3600:02d}:{seconds%3600//60:02d}:{seconds%60:02d}')
            if args.smoke and name in ['T','O']:
                resources['time']='01:00:00'
            for task in group:
                r = task.get('resources', {})
                resources['cpus'] = max(resources['cpus'], r.get('cpus', 1))
                if r.get('mem') and int(r['mem'].rstrip('G')) > int(resources['mem'].rstrip('G')):
                    resources['mem'] = r['mem']
                task.update(stage=name, node=node, smoke=args.smoke, months=months,
                            prerequisites=spec['depends'], parents=spec.get('parents', []))
            if args.max_task_cpus:
                resources['cpus'] = min(resources['cpus'], args.max_task_cpus)
            if args.max_task_memory_gib:
                resources['mem'] = f"{min(int(resources['mem'].rstrip('G')), args.max_task_memory_gib)}G"
            if args.max_task_minutes:
                h, m, sec = map(int, resources['time'].split(':'))
                seconds = min(h * 3600 + m * 60 + sec, args.max_task_minutes * 60)
                resources['time'] = f'{seconds//3600:02d}:{seconds%3600//60:02d}:{seconds%60:02d}'
            reuse = jobindex[node]['job_id'] if args.resume and node in jobindex and jobindex[node]['job_id'] in active else None
            pending = list(range(len(group)))
            if not reuse and args.resume and not (binding and name in binding['stale']):
                pending = pending_indices(node, group)
            complete = not pending
            if args.site_submit_limit is not None and not reuse and len(pending) > args.site_submit_limit:
                ap.error(f'{node} has {len(pending)} pending tasks, exceeding the site submit limit')

            # An active array submitted by the old launcher is held in Slurm as a chain.
            legacy_active = bool(reuse and ('chunk' not in jobindex[node] or jobindex[node].get('chained')))
            direct = [node_of[f'{name}.{p}'] for p in ([index-1] if legacy_active and index else predecessors[index])]
            if parallel or index == 0:
                direct += [node_of[n] for d in external_stages for n in stage_nodes.get(d, [])]
            info = dict(node=node, stage=name, index=index, group=group, resources=resources, chunk=size, source=source,
                        tasks=len(pending) or len(group), pending=pending, cpus=resources['cpus'], deps=sorted(set(direct)), reuse=reuse, complete=complete,
                        parallel=parallel, predecessors=predecessors[index], external=external_stages)
            if legacy_active:
                info['chain'] = name
            if reuse:
                old = jobindex[node].get('throttle', 8)  # the old launcher always used %8
                info['running'] = min(len(group), old)
            node_of[node] = len(nodes)
            stage_nodes[name].append(node)
            nodes.append(info)
    # Refuse before any submission when a task of a pending stage writes into a directory that no stage declares or creates
    #.
    pending_stages = {n['stage'] for n in nodes if not n['complete']}
    if pending_stages and not args.smoke:
        found = path_preflight.undeclared(path_preflight.analyse_once(P, report=pending_stages))
        if found and not args.dry_run:
            raise RuntimeError(path_preflight.refusal_message(found))
        print('path-preflight: '+('WARNING a real launch would refuse: '+path_preflight.refusal_message(found) if found else
              'every directory written by the pending stages ('+', '.join(sorted(pending_stages))+') is declared or created'),
              file=sys.stderr, flush=True)
    # The same for module names: a script must import the file its author meant, not another file of the same name that
    # sits earlier on sys.path.
    if pending_stages and not args.smoke:
        collisions = import_resolution.launch_findings(P, pending_stages)
        text = '; '.join(import_resolution.describe(c) for c in collisions[:5]) + (f'; and {len(collisions) - 5} more' if len(collisions) > 5 else '')
        if collisions and not args.dry_run:
            raise RuntimeError('Module-name collisions in the scripts of the pending stages: ' + text + '. Rename one of the files or review the import (pipeline/import_resolution_reviewed.json)')
        print('import-preflight: '+('WARNING a real launch would refuse: '+text if collisions else
              'every top-level import of the scripts of the pending stages ('+', '.join(sorted(pending_stages))+') resolves to one intended file'),
              file=sys.stderr, flush=True)
    throttle = array_throttles(
        [dict(tasks=n['tasks'], cpus=n['cpus'], deps=n['deps'], running=n.get('running', 0), chain=n.get('chain'),
              state='complete' if n['complete'] else 'active' if n['reuse'] else 'new') for n in nodes],
        args.max_concurrent_cpus, args.max_concurrent_jobs, args.max_running)
    if index_updates and not args.dry_run:
        for node, size in index_updates.items():
            jobindex[node]['chunk'] = size
            jobindex[node]['chained'] = True
        write_json(indexfile, jobindex)

    if not args.dry_run:
        has_arrays = any(n['tasks'] > 1 and not n['complete'] for n in nodes) or any(
            entry['tasks'] > 1 and entry['job_id'] in active for entry in jobindex.values())
        configure_rebalancer(root, args, has_arrays)

    running_cache, aside_state = {}, {}
    plan_tasks = [t for n in nodes for t in n['group']]

    def node_running(task):
        """True when the Slurm job of the task's node may be executing it now (unknown counts as running)."""
        node = task['node']
        entry = jobindex.get(node)
        if not entry or not (entry['job_id'] in active or node in submitted_here):
            return False
        seen = running_cache.get(node)
        if seen is None or time.monotonic()-seen[0] > 30:
            try:
                queued, _ = scheduler_view(entry['job_id'], node)
                seen = (time.monotonic(), bool(set(queued) & aside.RUNNING_STATES))
            except RuntimeError:
                seen = (time.monotonic(), True)
            running_cache[node] = seen
        return seen[1]

    def aside_leftovers(tasks, node):
        if not tasks:
            return {}
        if 'universe' not in aside_state:
            aside_state['universe'] = plan_tasks+aside.load_universe(root/'work', skip_stages=set(stage_groups))
        universe = aside_state['universe']
        mover = aside.Leftovers(root, universe=universe, running=node_running, actor='launcher', dry_run=args.dry_run,
                                hash_limit=aside.HASH_LIMIT_LAUNCHER, claims=aside_state.get('claims'),
                                handled=aside_state.setdefault('handled', set()))
        aside_state['claims'] = mover.claims
        try:
            report = mover.clear(tasks, 'leftovers of an earlier attempt without a valid receipt, moved before the retry of '+node)
        except aside.AsideRefused as error:
            if not args.dry_run:
                raise
            print('aside: WARNING a real launch would refuse: '+str(error), file=sys.stderr, flush=True)
            return dict(refused=str(error))
        return aside.summary(report)

    # Pass 2: submit in dependency order.
    node_jobs = {}  # node -> job id (reused active job, submitted job; the node name itself in a dry run)
    satisfied = set()
    closure = DependencyClosure()
    join_jobs = {}
    submission_in_progress = root/'work/submission_pending.json'
    if not args.dry_run:
        write_json(submission_in_progress, [info['node'] for info in nodes])
    for position, info in enumerate(nodes):
        name, node, index, group, resources = info['stage'], info['node'], info['index'], info['group'], info['resources']
        # Every dependency is one (stage, node, job) triple: the nodes of this stage it must wait for, and every
        # live node of each producer stage (from this plan, or recorded as active when the launch began).
        candidates = [(name, f'{name}.{p}', node_jobs[f'{name}.{p}']) for p in info['predecessors'] if f'{name}.{p}' in node_jobs]
        if info['parallel'] or index == 0:
            for d in info['external']:
                if d in stage_groups:
                    candidates += [(d, n, node_jobs[n]) for n, _ in stage_groups[d] if n in node_jobs]
                else:
                    candidates += [(d, n, j) for n, j in prior_jobs(d)]
        dependencies = [c[2] for c in candidates]
        unreduced = len(dependencies)
        if args.dry_run:
            # Nothing is asked of the scheduler about planned nodes; every planned dependency is treated as live.
            dependencies = reduce_dependencies(dependencies, closure)
        item = dict(node=node, tasks=len(group), dependencies=dependencies, unreduced_dependencies=unreduced, resources=resources,
                    task_ids=[t['id'] for t in group], chunk_size=info['chunk'], chunk_source=info['source'], group_mode='parallel' if info['parallel'] else 'chain')
        plan.append(item)
        if info['reuse']:
            node_jobs[node] = info['reuse']
            item.update(job_id=info['reuse'], reused_active_job=True,
                        array_indices=jobindex[node].get('indices', list(range(len(group)))))
            print(json.dumps(item,sort_keys=True),flush=True)
            continue
        if info['complete']:
            item['reused_receipts']=True
            print(json.dumps(item,sort_keys=True),flush=True)
            continue
        limit = throttle[position]
        pending = info['pending']
        if len(pending) < len(group):
            item.update(array_indices=pending,
                        retained_tasks=[t['id'] for i, t in enumerate(group) if i not in pending])
        item['throttle'] = limit
        # Leftovers of earlier failed attempts (files no valid receipt lists) are moved aside before the retry is
        # submitted, so exclusive writers do not stop on them. Never deletes; a dry run only reports.
        cleared = aside_leftovers([t for i, t in enumerate(group) if i in pending], node)
        if cleared:
            item['aside'] = cleared
        if args.dry_run:
            print(json.dumps(item, sort_keys=True))
            node_jobs[node] = node
            closure.record(node, [c[2] for c in candidates])
            continue
        taskdir = root/'work/tasks'
        taskdir.mkdir(parents=True, exist_ok=True)
        (root/'work/logs').mkdir(exist_ok=True)
        taskfile = taskdir/(node+'.json')
        taskfile.write_text(json.dumps(group, indent=2)+'\n')
        command = [interpreter, str(P/'pipeline/task.py'), str(taskfile)]
        rendered = (P/'slurm/runner.sbatch').read_text()
        substitutions = dict(PARTITION=args.partition, QOS=args.qos, ACCOUNT_DIRECTIVE=f'#SBATCH --account={args.account}' if args.account else '',
                             PACKAGE_DIR=shlex.quote(str(P)), CPUS=str(resources['cpus']), MEM=resources['mem'], TIME=resources['time'], COMMAND=shlex.quote(shlex.join(command)))
        for key, value in substitutions.items():
            rendered = rendered.replace('@'+key+'@', value)
        if not args.qos:
            rendered = rendered.replace('#SBATCH --qos=\n', '')
        if not args.partition:
            rendered = rendered.replace('#SBATCH --partition=\n', '')
        script = taskdir/(node+'.sbatch')
        script.write_text(rendered)
        logs = root/'work/logs'
        cmd = ['sbatch', '--parsable', '--job-name=fin516-'+node, '--export=ALL',
               '--output='+str(logs/'%x-%j.out'), '--error='+str(logs/'%x-%j.err')]
        if len(group) > 1:
            indices = f'0-{len(group)-1}' if len(pending) == len(group) else ','.join(map(str, pending))
            cmd += [f'--array={indices}%{limit}']
        dependency_rejections = 0
        deadline = time.monotonic() + args.submit_limit_wait_seconds

        def wait_for_budget(result, label):
            codes = ('QOSMaxSubmitJob', 'QOSGrpSubmitJob', 'AssocMaxSubmitJob', 'AssocGrpSubmitJob')
            diagnostic = result.stderr.strip()
            if not any(code in diagnostic for code in codes):
                return False
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise RuntimeError(f'Slurm submit limit for {label}. Check site limits or reduce --max-array-tasks: {diagnostic}')
            print(f'Waiting for the Slurm submit budget for {label}: {diagnostic}', file=sys.stderr, flush=True)
            time.sleep(min(30, remaining))
            return True

        while True:
            # Re-ask the scheduler before every attempt: a dependency that finished
            # during a long throttle may have been purged (MinJobAge) and would be rejected.
            live = resolve_dependencies(node, candidates, receipts_problem, satisfied)
            dependencies = reduce_dependencies(live, closure)

            def submit_join(chunk):
                key = tuple(chunk)
                while key not in join_jobs:
                    joined = subprocess.run(['sbatch', '--parsable', '--job-name=fin516-join-'+node, '--time=00:05:00', '--cpus-per-task=1', '--mem=100M',
                                             *(['--partition='+args.partition] if args.partition else []), '--output='+str(root/'work/logs'/('join-'+node+'-%j.out')),
                                             *(['--qos='+args.qos] if args.qos else []), *(['--account='+args.account] if args.account else []),
                                             '--kill-on-invalid-dep=yes', '--dependency=afterok:'+':'.join(chunk), '--wrap=true'], text=True, capture_output=True)
                    if joined.returncode == 0:
                        join_jobs[key] = joined.stdout.strip().split(';')[0]
                        closure.record(join_jobs[key], chunk)
                    elif not wait_for_budget(joined, 'join for '+node):
                        raise RuntimeError(f'Slurm rejected join for {node}: {joined.stderr.strip()}')
                return join_jobs[key]
            dependencies = join_dependencies(dependencies, args.max_dependencies, submit_join)
            attempt = cmd + (['--kill-on-invalid-dep=yes', '--dependency=afterok:'+':'.join(dependencies)] if dependencies else [])
            submitted=subprocess.run(attempt+[str(script)],text=True,capture_output=True,env=env)
            if submitted.returncode==0:
                job=submitted.stdout.strip().split(';')[0]
                item['dependencies']=dependencies
                item['live_dependencies']=len(live)
                closure.record(job, live)
                break
            if wait_for_budget(submitted, node):
                continue
            if 'Job dependency problem' in submitted.stderr and dependency_rejections < 3:
                # The job may have been purged between the check and sbatch; the next
                # pass re-verifies it. A dependency the scheduler still reports live
                # but sbatch keeps rejecting fails loudly after three passes.
                dependency_rejections += 1
                time.sleep(2)
                continue
            raise RuntimeError(f'Slurm rejected {node}: {submitted.stderr.strip()}')
        node_jobs[node] = submitted_here[node] = job
        jobindex[node]=dict(job_id=job,tasks=len(group),chunk=info['chunk'],throttle=limit,chained=not info['parallel'],indices=pending)
        write_json(indexfile, jobindex)
        item['job_id'] = job
        print(json.dumps(item, sort_keys=True), flush=True)
        write_json(root/'work/submission.json', plan)
    if not args.dry_run:
        write_json(root/'work/submission.json', plan)
        submission_in_progress.unlink()
    return 0
