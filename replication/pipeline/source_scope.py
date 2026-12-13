"""Per-stage numerical source hashes and the infrastructure hash.

A receipt binds two things about the source tree:

* the NUMERICAL hash of its stage: the stage's own code roots plus the shared roots, as
  declared in numerical_scopes.json (everything that can change a number). It is strict:
  a drifted numerical hash makes the stage, and every stage downstream of it, stale;
* the INFRASTRUCTURE hash: every other *.py file of the package (pipeline/*.py such as
  task.py, the launcher and the adapters, plus tests) and pipeline/*.json other than the
  protocol. It is recorded in receipts and in work/source_change_log.json, and never
  rejects a receipt.

Receipts written by earlier releases carry only a whole-tree map of *.py hashes. They stay
valid: their numerical state is judged by comparing the old per-file hashes of the stage's
own *.py files with the current files (an infrastructure-only change is accepted).
"""
import ast
import hashlib
import json
from pathlib import Path

P = Path(__file__).resolve().parents[1]
EXCLUDED_PARTS = {'__pycache__'}
EXCLUDED_SUFFIXES = ('.md', '.pyc', '.sbatch')


def _digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def scopes(package=P):
    return json.loads((package/'pipeline/numerical_scopes.json').read_text())


def _expand(package, roots):
    files = set()
    for root in roots:
        path = package/root
        if path.is_file():
            files.add(root)
        elif path.is_dir():
            for file in path.rglob('*'):
                relative = file.relative_to(package)
                if (file.is_file() and not (set(relative.parts) & EXCLUDED_PARTS)
                        and not file.name.endswith(EXCLUDED_SUFFIXES)):
                    files.add(str(relative))
    return sorted(files)


def scope_files(stage, package=P):
    """Sorted relative paths in the numerical scope of a stage (shared roots included)."""
    document = scopes(package)
    return _expand(package, [*document['shared'], *document['stages'].get(stage, [])])


def all_numerical_files(package=P):
    document = scopes(package)
    roots = list(document['shared'])
    for stage_roots in document['stages'].values():
        roots += stage_roots
    return set(_expand(package, roots))


def _combine(files):
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def numerical_source(stage, package=P, cache=None):
    """{'stage','sha256','files'} for the stage's numerical scope; cache maps path -> digest."""
    cache = {} if cache is None else cache
    files = {}
    for relative in scope_files(stage, package):
        if relative not in cache:
            cache[relative] = _digest(package/relative)
        files[relative] = cache[relative]
    return dict(stage=stage, sha256=_combine(files), files=files)


def infrastructure_source(package=P, cache=None):
    """{'sha256','files'} of every package *.py (and pipeline/*.json) outside every numerical scope."""
    cache = {} if cache is None else cache
    numerical = all_numerical_files(package)
    candidates = [str(p.relative_to(package)) for p in sorted(package.rglob('*.py')) if '__pycache__' not in p.parts]
    candidates += [str(p.relative_to(package)) for p in sorted((package/'pipeline').glob('*.json'))]
    files = {}
    for relative in sorted(set(candidates) - numerical):
        if relative not in cache:
            cache[relative] = _digest(package/relative)
        files[relative] = cache[relative]
    return dict(sha256=_combine(files), files=files)


def changed_files(old, new):
    """Relative paths whose hash differs, appeared or disappeared between two file maps."""
    return sorted(k for k in set(old) | set(new) if old.get(k) != new.get(k))


def receipt_drift(stage, receipt, package=P, cache=None):
    """None when the receipt's numerical source matches the current tree, else a description.

    The description holds format ('current' or 'older'), old/new numerical hashes, the changed
    files and a drift_id (stable for one old-to-new change; used to record an adoption).
    """
    current = numerical_source(stage, package, cache)
    recorded = receipt.get('numerical_source')
    if recorded is not None:
        if recorded['sha256'] == current['sha256']:
            return None
        changed = changed_files(recorded.get('files', {}), current['files'])
        return dict(format='current', old=recorded['sha256'], new=current['sha256'], files=changed,
                    drift_id=recorded['sha256'][:16]+'->'+current['sha256'][:16])
    # Older-format receipt: only a whole-tree map of *.py hashes exists. Compare the stage's own
    # *.py files; data files of the scope cannot be compared and an infrastructure change is ignored.
    old = receipt.get('source_sha256', {})
    changed = sorted(k for k, v in current['files'].items() if k.endswith('.py') and old.get(k) != v)
    if not changed:
        return None
    marker = _combine({k: [old.get(k), current['files'][k]] for k in changed})
    return dict(format='older', old=None, new=current['sha256'], files=changed,
                drift_id='older:'+marker[:16]+'->'+current['sha256'][:16])


def downstream(graph, stages):
    """The given stages plus every stage that transitively depends on one of them."""
    result = set(stages)
    changed = True
    while changed:
        changed = False
        for name, spec in graph.items():
            if name not in result and set(spec.get('depends', [])) & result:
                result.add(name)
                changed = True
    return result


# ---- closure check (used by tests; never at run time) -------------------------------------------

def _search_dirs(package, script):
    return [script.parent, package, package.parent]


def _module_file(package, script, name):
    parts = name.split('.')
    for base in _search_dirs(package, script):
        for candidate in (base.joinpath(*parts).with_suffix('.py'), base.joinpath(*parts, '__init__.py')):
            if candidate.is_file() and package in candidate.resolve().parents:
                return candidate.resolve()
    return None


def closure(package, scripts, dispatchers=()):
    """Files reachable from scripts by imports and path literals that name existing package files.

    A dispatcher (a script that names the scripts of several stages) contributes its imports only."""
    skip = {str((package/d).resolve()) for d in dispatchers}
    package = package.resolve()
    seen, queue = set(), [Path(package/s).resolve() for s in scripts if str(s).endswith('.py')]
    while queue:
        script = queue.pop()
        if script in seen:
            continue
        seen.add(script)
        try:
            tree = ast.parse(script.read_text())
        except (SyntaxError, UnicodeDecodeError):
            continue
        names, literals = set(), set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names |= {a.name for a in node.names}
            elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                names.add(node.module)
                names |= {node.module+'.'+a.name for a in node.names}
            elif isinstance(node, ast.Constant) and isinstance(node.value, str) and 2 < len(node.value) < 200:
                literals.add(node.value)
        for name in names:
            found = _module_file(package, script, name)
            if found:
                queue.append(found)
        for text in (() if str(script) in skip else literals):
            if text.endswith('.py') and '\n' not in text:
                for base in (script.parent, package, package/'code'):
                    candidate = (base/text)
                    if candidate.is_file() and package in candidate.resolve().parents:
                        queue.append(candidate.resolve())
    return {str(p.relative_to(package)) for p in seen}
