"""Which files a task receipt lists, and how prerequisite receipts are verified.

Several tasks of one stage run at once and write under one shared parent
directory (for example every D task writes below prices/). A task must therefore
record only files that belong to it and are final:

* atomic-write staging names are never products (see is_staging);
* a task whose payload names a month (and a market) lists only the files of that
  month (and market) below its declared parent;
* any other task lists its declared outputs, or, when it declares none, its
  parent directory without staging names, skipping a file that changes while it
  is being read (a sibling task is still writing it).

Verification of prerequisite receipts is strict for every real output: the file
must exist and match a recorded hash. Staging entries found in older receipts are
ignored, and a file that several receipts list with different hashes (a shared
file that a later task rewrote) must match one of the recorded versions.
"""
import json
import os
import re
from pathlib import Path

STAGING_SUFFIXES = ('.tmp', '.partial', '.part')
_NUMBERED_TEMPORARY = re.compile(r'\.tmp\.\d+$')
_STAGING_DIRECTORY = re.compile(r'_stage_[0-9a-f]{32}$')


def is_staging(relative):
    """True for an atomic-write staging file, or anything inside a staging directory.

    The owner writers stage with: .<name>.<pid>.<uuid>.tmp (stage_io), .<name>.<random>.partial
    and .<name>.<random>.tmp (mkstemp helpers), .<name>.tmp, <name>.<ext>.tmp (for example
    x.parquet.tmp, acceptance.json.tmp), <name>.tmp.<pid> (receipt writer), <name>.<ext>.part,
    and the lags_v4_stage_<uuid> directory. A bare visible name such as result.tmp is not
    treated as staging, because it carries no real extension in front of the suffix.
    """
    parts = str(relative).replace('\\', '/').split('/')
    name = parts[-1]
    if _NUMBERED_TEMPORARY.search(name):
        return True
    for suffix in STAGING_SUFFIXES:
        if name.endswith(suffix):
            stem = name[:-len(suffix)]
            if name.startswith('.') or '.' in stem:
                return True
    return any(_STAGING_DIRECTORY.search(part) for part in parts)


def task_scope(task):
    """(month, market) named by the task payload, either may be None."""
    payload = task.get('payload') or {}
    return payload.get('month'), payload.get('market')


def belongs_to_task(relative, month, market):
    """True when a path below a declared parent is this task's own (payload month/market)."""
    if month is None:
        return True
    text = str(relative)
    return month in text and (market is None or market in text)


def walk_files(path):
    """Sorted files below a directory; a directory that disappears mid-walk is skipped."""
    found = []
    for base, directories, names in os.walk(path):
        directories.sort()
        for name in names:
            found.append(Path(base) / name)
    return sorted(found)


def fingerprint(file, digest, tolerate_change):
    """{'bytes','sha256'} of a file; None when tolerated and a writer is still active or the file is gone."""
    try:
        before = file.stat()
        entry = dict(bytes=before.st_size, sha256=digest(file))
        after = file.stat()
    except FileNotFoundError:
        if tolerate_change:
            return None
        raise
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        if tolerate_change:
            return None
        raise RuntimeError('Output changed while it was recorded: '+str(file))
    return entry


def file_version(path):
    stat = path.stat()
    return stat.st_ino, stat.st_mtime_ns, stat.st_size


def before_outputs(task, rooted):
    """Snapshot only for exclusive phases sharing directories with earlier phases."""
    if not task.get('capture_changes'):
        return None
    return {f: file_version(f) for target in task['outputs']
            for f in walk_files(rooted(target)) if not is_staging(f)}


def collect_outputs(task, root, rooted, digest, before=None):
    """The receipt's `outputs` mapping for a finished task."""
    declared = bool(task.get('outputs'))
    month, market = task_scope(task)
    scoped = month is not None
    outputs = {}
    for target in task.get('outputs', task.get('parents', [])):
        path = rooted(target)
        if declared and not path.exists():
            raise FileNotFoundError('Declared task output absent: '+str(path))
        if path.is_file():
            candidates = [(path, path.name)]
        elif path.is_dir():
            candidates = [(file, str(file.relative_to(path))) for file in walk_files(path)]
        else:
            candidates = []
        own = 0
        for file, relative in candidates:
            if is_staging(relative):
                continue
            if before is not None and before.get(file) == file_version(file):
                continue
            if scoped and not belongs_to_task(relative, month, market):
                continue
            entry = fingerprint(file, digest, tolerate_change=not (declared or scoped))
            if entry is None:
                continue
            own += 1
            outputs[str(file.relative_to(root))] = entry
        if scoped and own == 0 and path.is_dir():
            raise FileNotFoundError('Task produced no file for '+' '.join(x for x in (month, market) if x)+' below '+str(path))
    if task.get('capture_changes') and (before is None or not outputs):
        raise RuntimeError('Exclusive phase has no verified changes')
    return outputs


def recorded_versions(receipt_paths):
    """{relative path: [entry, ...]} over every non-staging output of the given receipts."""
    versions = {}
    for path in receipt_paths:
        for relative, entry in json.loads(Path(path).read_text()).get('outputs', {}).items():
            if not is_staging(relative):
                versions.setdefault(relative, []).append(entry)
    return versions


def verify_prerequisites(root, receipt_paths, digest):
    """Raise unless every real output listed by the receipts exists and matches a recorded hash.

    Each file is hashed once. Staging entries (older receipts may list a sibling's in-flight
    file) are ignored; a missing final output is never tolerated.
    """
    for relative, entries in sorted(recorded_versions(receipt_paths).items()):
        generated = Path(root)/relative
        if not generated.is_file():
            raise RuntimeError('Prerequisite output hash changed: '+str(generated)+' (file missing)')
        if digest(generated) not in {e['sha256'] for e in entries}:
            raise RuntimeError('Prerequisite output hash changed: '+str(generated))
