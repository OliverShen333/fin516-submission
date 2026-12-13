"""Set aside the unreceipted leftovers of a failed task before the task is submitted again or starts.

Several writers create their files exclusively (atomic parquet, month records, step logs): a second
attempt that finds a file of the first attempt stops with FileExistsError. A failed task never gets a
receipt, so nothing owns what it left behind.

Before a task without a valid receipt is submitted (launcher) and again when it starts (task wrapper),
every file below the task's declared output paths that no valid receipt lists is MOVED, never deleted,
to <run root>/aside/<UTC time>/<task label>/<path relative to the run root>, with a manifest
<run root>/aside/<UTC time>/<task label>.manifest.json (task, reason, files, sizes, sha256).

What counts as a task's leftovers
    * files below its declared `outputs` (or, without `outputs`, its `parents`), narrowed to the task's
      month and market when the payload names them (the rule collect_outputs uses for receipts);
      atomic-write staging names and exclusive step logs are included;
    * the step logs work/logs/models_<stage>/<step number>_* of a final23_models/pipeline.py command.
What is never moved
    * a file that any valid receipt (status succeeded) lists, whichever task or stage wrote it;
    * a symbolic link, a path outside the run root, the run's own bookkeeping (receipts, failures, task
      files, task locks, the job index, the environment, aside folders) and files older than the end of
      the init stage (they are inputs, not products);
    * a file that a live task may own: another task whose declared paths (and month/market) cover it and
      whose task lock is held or whose Slurm job is running. These files are reported as deferred.
Refused with a clear message (nothing moved for that task): an unreadable receipt, and an unreceipted
file that lies below the declared paths of a task of ANOTHER stage that has a valid receipt.

Two tasks never move each other's live files: a task takes its task lock first, then the run-wide
aside lock; every move happens under the aside lock after the other tasks' locks were probed.
"""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

try:
    from pipeline.receipt_outputs import belongs_to_task, task_scope, walk_files
except ImportError:  # launcher: pipeline/ is the script directory
    from receipt_outputs import belongs_to_task, task_scope, walk_files

PROTECTED_WORK_DIRECTORIES = ('receipts', 'failures', 'tasks', 'task-locks', 'venv', 'research_layout')
PROTECTED_WORK_FILES = frozenset({'job_index.json', 'submission.json', 'source_change_log.json', 'launcher.lock', 'aside.lock',
                                  'rebalance.json', 'rebalance.lock', 'rebalance.log', 'environment.json'})
RUNNING_STATES = frozenset({'RUNNING', 'COMPLETING', 'CONFIGURING', 'SUSPENDED', 'SIGNALING', 'STAGE_OUT', 'RESIZING'})
LOCK_WAIT_SECONDS = 900
HASH_LIMIT_LAUNCHER = 1 << 30


class AsideRefused(RuntimeError):
    """Leftovers cannot be attributed safely; nothing was moved for the task."""


def make_rooted(root):
    root = Path(root)
    roots = {'data': root/'data', 'results': root/'results', 'work': root/'work', 'paper': root/'paper'}

    def rooted(value):
        if ':' in value:
            kind, rel = value.split(':', 1)
            return roots[kind]/rel
        return root/value
    return rooted


def label_of(task):
    return task['node']+'.'+task['id'].replace('/', '_')


def lock_name(task):
    return task['stage']+'.'+task['id'].replace('/', '_')+'.lock'


def earlier_attempt(task, work):
    """True when this task ran before: a failure record or a log of the wrapper exists. The wrapper looks for
    leftovers only then, because it must read every receipt to decide ownership, which a first attempt never needs."""
    label = label_of(task)
    work = Path(work)
    return (work/'failures'/(label+'.json')).exists() or any((work/'logs').glob(label+'.*'))


def declared_roots(task, rooted):
    return [rooted(t) for t in task.get('outputs', task.get('parents', []))]


def step_log_pattern(task, work):
    """(directory, file prefix) of the exclusive step logs of a final23_models/pipeline.py --stage S --step N command."""
    for command in task.get('commands') or []:
        if not command or not str(command[0]).endswith('final23_models/pipeline.py'):
            continue
        arguments = [str(x) for x in command[1:]]
        try:
            stage = arguments[arguments.index('--stage')+1]
            step = int(arguments[arguments.index('--step')+1])
        except (ValueError, IndexError):
            continue
        return work/'logs'/('models_'+stage+('_smoke' if task.get('smoke') else '')), f'{step:04d}_'
    return None


class Claim:
    """What one group of tasks (identical declarations) covers: used to ask whether a file may belong to it."""

    def __init__(self, task, rooted, work):
        self.stage = task['stage']
        self.roots = [str(p) for p in declared_roots(task, rooted)]
        self.month, self.market = task_scope(task)
        pattern = step_log_pattern(task, work)
        self.step = (str(pattern[0]), pattern[1]) if pattern else None
        self.key = (self.stage, tuple(self.roots), self.month, self.market, self.step)
        self.tasks = [task]

    def covers(self, path):
        text = str(path)
        for root in self.roots:
            if text == root:
                return belongs_to_task(Path(text).name, self.month, self.market)
            if text.startswith(root.rstrip('/')+'/'):
                return belongs_to_task(text[len(root.rstrip('/'))+1:], self.month, self.market)
        if self.step:
            directory, prefix = self.step
            return text.startswith(directory+'/'+prefix)
        return False


def load_universe(work, skip_stages=()):
    """Every task of the node files the launcher wrote (work/tasks/*.json)."""
    tasks = []
    for path in sorted((Path(work)/'tasks').glob('*.json')):
        try:
            group = json.loads(path.read_text())
        except (OSError, ValueError):
            continue  # a node file that is being written
        for task in group if isinstance(group, list) else []:
            if isinstance(task, dict) and 'stage' in task and 'id' in task and 'node' in task and task['stage'] not in skip_stages:
                tasks.append(task)
    return tasks


_RECEIPT_CACHE = {}
_INDEX_MEMO = [None, None]


def receipt_index(work):
    """({path relative to the run root: [receipt names]}, {names}) over every listed output (staging entries too) of the
    receipts with status succeeded. An unreadable receipt raises AsideRefused. Parsed receipts and the finished index
    are cached by file stamp, so repeated calls inside one launch only stat the receipt files."""
    directory = Path(work)/'receipts'
    files = sorted(directory.glob('*.json')) if directory.is_dir() else []
    stamps = []
    for path in files:
        stat = path.stat()
        stamps.append((str(path), stat.st_mtime_ns, stat.st_size))
    key = tuple(stamps)
    if _INDEX_MEMO[0] == key:
        return _INDEX_MEMO[1]
    owners, names = {}, set()
    for path, (_, mtime, size) in zip(files, stamps):
        cached = _RECEIPT_CACHE.get(str(path))
        if cached is None or cached[0] != (mtime, size):
            try:
                body = json.loads(path.read_text())
                ok = body.get('status', 'succeeded') == 'succeeded'
                outputs = list(body.get('outputs', {})) if ok else []
            except (OSError, ValueError, AttributeError) as error:
                raise AsideRefused(f'Receipt {path.name} cannot be read ({error}); ownership of files cannot be decided, so nothing is set aside') from error
            cached = _RECEIPT_CACHE[str(path)] = ((mtime, size), ok, outputs)
        if cached[1]:
            name = path.name[:-len('.json')]
            names.add(name)
            for relative in cached[2]:
                owners.setdefault(relative, []).append(name)
    result = (owners, names)
    _INDEX_MEMO[0], _INDEX_MEMO[1] = key, result
    return result


def lock_held(path):
    """True when another open file description holds the task lock. Unknown (locking unsupported) counts as held."""
    try:
        descriptor = os.open(path, os.O_RDONLY)
    except FileNotFoundError:
        return False
    try:
        fcntl.flock(descriptor, fcntl.LOCK_SH | fcntl.LOCK_NB)
        fcntl.flock(descriptor, fcntl.LOCK_UN)
        return False
    except BlockingIOError:
        return True
    except OSError:
        return True
    finally:
        os.close(descriptor)


def acquire(path, seconds=LOCK_WAIT_SECONDS):
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = path.open('a')
    deadline = time.monotonic()+seconds
    while True:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return stream
        except BlockingIOError:
            if time.monotonic() > deadline:
                stream.close()
                raise RuntimeError('The run-wide aside lock stayed busy for %d s: %s' % (seconds, path))
            time.sleep(0.2)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def utc(seconds=None):
    return time.strftime('%Y%m%dT%H%M%SZ', time.gmtime(seconds))


def write_manifest(path, body):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name('.'+path.name+'.'+str(os.getpid())+'.tmp')
    temporary.write_text(json.dumps(body, indent=2)+'\n')
    temporary.replace(path)


def release_directory(source):
    """A leftover may sit in a directory copied from the read-only release tree (mode 0555): renaming a file
    out of a directory needs write access to it, so give the owner that access first. Only the run's own
    directories are touched: the caller moves files that lie below the run root."""
    parent = Path(source).parent
    if parent.is_dir() and not parent.is_symlink() and not os.access(parent, os.W_OK):
        parent.chmod(parent.stat().st_mode | 0o700)


def move(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(str(destination))
    release_directory(source)
    try:
        os.rename(source, destination)
    except OSError as error:
        if error.errno != 18:  # EXDEV: another file system, copy and verify, then remove
            raise
        shutil.copy2(source, destination)
        if digest(source) != digest(destination):
            destination.unlink()
            raise RuntimeError('Copy to the aside folder differs from the original: '+str(source))
        Path(source).unlink()


class Leftovers:
    """Finds, classifies and moves the leftovers of tasks without a valid receipt."""

    def __init__(self, root, rooted=None, universe=None, running=None, actor='launcher', job_id=None, dry_run=False,
                 hash_limit=None, stamp=None, aside_root=None, claims=None, handled=None):
        self.root = Path(root)
        self.work = self.root/'work'
        self.rooted = rooted or make_rooted(self.root)
        self.universe = universe if universe is not None else load_universe(self.work)
        self.running = running or (lambda task: False)
        self.actor, self.job_id, self.dry_run = actor, job_id, dry_run
        self.hash_limit = hash_limit
        self.stamp = stamp or utc()
        self.aside_root = aside_root or self.root/'aside'
        self.walks = {}
        self.live_memo = {}
        self.claims = claims if claims is not None else self._claims()
        self.handled = handled if handled is not None else set()  # paths already moved or reported by an earlier call of this launch
        init = self.work/'receipts/init.0.0.json'
        self.products_after = init.stat().st_mtime_ns if init.is_file() else None

    def _claims(self):
        groups = {}
        for task in self.universe:
            claim = Claim(task, self.rooted, self.work)
            if claim.key in groups:
                groups[claim.key].tasks.append(task)
            else:
                groups[claim.key] = claim
        return list(groups.values())

    # ---- candidates ------------------------------------------------------------------------------
    def walk(self, path):
        key = str(path)
        if key not in self.walks:
            if path.is_file() or path.is_symlink():
                self.walks[key] = [(path, path.name)]
            elif path.is_dir():
                self.walks[key] = [(f, str(f.relative_to(path))) for f in walk_files(path)]
            else:
                self.walks[key] = []
        return self.walks[key]

    def candidates(self, task):
        month, market = task_scope(task)
        found = {}
        for path in declared_roots(task, self.rooted):
            for file, relative in self.walk(path):
                if month is None or belongs_to_task(relative, month, market):
                    found[str(file)] = file
        pattern = step_log_pattern(task, self.work)
        if pattern and pattern[0].is_dir():
            for file in sorted(pattern[0].iterdir()):
                if file.name.startswith(pattern[1]):
                    found[str(file)] = file
        return [found[k] for k in sorted(found)]

    def excluded(self, file):
        """A reason the file is not a product of any task, or None."""
        if file.is_symlink():
            return 'symbolic link'
        try:
            relative = file.relative_to(self.root)
        except ValueError:
            return 'outside the run root'
        parts = relative.parts
        if parts[0] == 'aside':
            return 'inside an aside folder'
        if parts[0] == 'work' and len(parts) > 1 and (parts[1] in PROTECTED_WORK_DIRECTORIES or (len(parts) == 2 and parts[1] in PROTECTED_WORK_FILES)):
            return 'run bookkeeping'
        try:
            if self.products_after is not None and file.stat().st_mtime_ns < self.products_after:
                return 'older than the init stage (an input, not a product)'
        except FileNotFoundError:
            return 'already gone'
        return None

    # ---- liveness --------------------------------------------------------------------------------
    def live(self, task):
        key = (task['stage'], task['id'])
        if key not in self.live_memo:
            self.live_memo[key] = lock_held(self.work/'task-locks'/lock_name(task)) or bool(self.running(task))
        return self.live_memo[key]

    # ---- classification --------------------------------------------------------------------------
    def classify(self, task, file, owners, receipted, planned):
        """('move', None) | ('deferred', reason) | ('skip', reason); raises AsideRefused on ambiguity."""
        relative = str(file.relative_to(self.root))
        if relative in owners:
            return 'skip', 'owned by receipt '+owners[relative][0]
        reason = self.excluded(file)
        if reason:
            return 'skip', reason
        for claim in self.claims:
            if not claim.covers(file):
                continue
            for other in claim.tasks:
                if (other['stage'], other['id']) == (task['stage'], task['id']):
                    continue
                if self.live(other):
                    return 'deferred', 'a live task may own it: '+label_of(other)
            for other in claim.tasks:
                if other['stage'] != task['stage'] and label_of(other) in receipted and (other['stage'], other['id']) not in planned:
                    raise AsideRefused(
                        f'Cannot set aside {relative} for {label_of(task)}: no receipt lists it, but it lies below the declared output of '
                        f'{label_of(other)} (stage {other["stage"]}), which has a valid receipt. Ownership is ambiguous; inspect the file '
                        f'and move it by hand, or fix the receipts. Nothing was moved for {label_of(task)}.')
        return 'move', None

    # ---- the operation ---------------------------------------------------------------------------
    def clear(self, tasks, reason):
        """Move the leftovers of the given tasks (all without a valid receipt). Returns a report dict."""
        tasks = sorted(tasks, key=label_of)
        report = dict(tasks={}, moved=0, deferred=0, bytes=0, manifests=[])
        if not tasks:
            return report
        lock = None if self.dry_run else acquire(self.work/'aside.lock')
        try:
            owners, receipted = receipt_index(self.work)
            planned = {(t['stage'], t['id']) for t in tasks}
            claimed = set()
            plans = {}
            for task in tasks:
                move_list, deferred = [], []
                for file in self.candidates(task):
                    if str(file) in claimed or str(file) in self.handled:
                        continue
                    kind, why = self.classify(task, file, owners, receipted, planned)
                    if kind == 'move':
                        claimed.add(str(file))
                        self.handled.add(str(file))
                        move_list.append(file)
                    elif kind == 'deferred':
                        deferred.append((file, why))
                plans[label_of(task)] = (task, move_list, deferred)
            for name, (task, move_list, deferred) in plans.items():
                if not move_list and not deferred:
                    continue
                entry = report['tasks'][name] = dict(files=[], deferred=[dict(path=str(f.relative_to(self.root)), why=w) for f, w in deferred])
                report['deferred'] += len(deferred)
                if not move_list:
                    continue
                folder, manifest = self.destination(name)
                records = []
                for file in move_list:
                    try:
                        stat = file.stat()
                    except FileNotFoundError:
                        continue
                    relative = str(file.relative_to(self.root))
                    if self.hash_limit is None or stat.st_size <= self.hash_limit:
                        checksum, note = digest(file), None
                    else:
                        checksum, note = None, 'not hashed: %d bytes exceeds the login-node limit of %d' % (stat.st_size, self.hash_limit)
                    item = dict(path=relative, aside=str((folder/relative).relative_to(self.root)), bytes=stat.st_size, sha256=checksum,
                                modified_utc=utc(stat.st_mtime))
                    if note:
                        item['note'] = note
                    records.append(item)
                body = dict(task=name, stage=task['stage'], task_id=task['id'], node=task['node'], reason=reason, moved_by=self.actor,
                            job_id=self.job_id, time_utc=self.stamp, status='planned' if self.dry_run else 'moving',
                            files=records, deferred=entry['deferred'])
                entry['files'] = records
                entry['manifest'] = str(manifest.relative_to(self.root))
                report['moved'] += len(records)
                report['bytes'] += sum(r['bytes'] for r in records)
                if self.dry_run:
                    continue
                write_manifest(manifest, body)
                for item in records:
                    try:
                        move(self.root/item['path'], self.root/item['aside'])
                        item['moved'] = True
                    except FileNotFoundError:
                        item['moved'] = False  # taken away by someone else meanwhile
                body['status'] = 'moved'
                write_manifest(manifest, body)
                report['manifests'].append(str(manifest.relative_to(self.root)))
        finally:
            if lock:
                lock.close()
        return report

    def destination(self, name):
        folder = self.aside_root/self.stamp/name
        manifest = self.aside_root/self.stamp/(name+'.manifest.json')
        suffix = 1
        while manifest.exists() or folder.exists():
            suffix += 1
            folder = self.aside_root/(self.stamp+'-'+str(suffix))/name
            manifest = self.aside_root/(self.stamp+'-'+str(suffix))/(name+'.manifest.json')
        return folder, manifest


def summary(report):
    """Short, stable form for plan lines and receipts; empty when nothing happened."""
    if not report['tasks']:
        return {}
    return dict(files=report['moved'], bytes=report['bytes'], deferred=report['deferred'], manifests=report['manifests'],
                tasks=sorted(k for k, v in report['tasks'].items() if v['files']))


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description='List (default) or set aside the unreceipted leftovers of every task that has no receipt.')
    parser.add_argument('--run-root', type=Path, required=True)
    parser.add_argument('--apply', action='store_true', help='Move the files (only with no fin516 job of the run live)')
    args = parser.parse_args(argv)
    root = args.run_root.resolve()
    universe = load_universe(root/'work')
    _, receipted = receipt_index(root/'work')
    pending = [t for t in universe if label_of(t) not in receipted]
    leftovers = Leftovers(root, universe=universe, dry_run=not args.apply, hash_limit=HASH_LIMIT_LAUNCHER)
    report = leftovers.clear(pending, 'manual aside of leftovers of tasks without a valid receipt')
    print(json.dumps(summary(report), indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    sys.exit(main())
