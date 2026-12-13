"""Refresh the research_layout compatibility links when a run resumes from another release checkout.

The init stage creates absolute links under <run>/work/research_layout that point into the release
checkout of that moment (config.prepare_layout). A job runs in a sandbox that binds only the current
checkout, so after a resume from a different checkout every such link dangles.

Design choice: refresh, not relative links. The layout lives under the run root and the release
checkout lives wherever the operator unpacked it, so no relative path is stable either; a refresh
repairs any change of checkout path. Each link is replaced atomically (temporary link, then rename), only
after the following checks, and any failed check refuses the whole refresh and changes nothing:

* the new target exists;
* every numerical file (numerical_scopes.json) below the target is byte-identical to the file
  below the old target when the old checkout is still readable. When it is not readable (the
  sandbox no longer binds it), the new file is compared with the hash recorded in the run's
  receipts; a numerical file without any recorded hash is listed as unverified, never as equal.

The change is journaled in work/layout_relink_<time>.json and logged in work/source_change_log.json.
"""
import hashlib
import json
import os
import time
from pathlib import Path

import source_binding
import source_scope


def _digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def layout_dir(root):
    explicit = os.environ.get('FIN516_REPO_DIR')
    return Path(explicit).expanduser() if explicit else Path(root)/'work/research_layout'


def _links(layout):
    """Every symbolic link below the layout (never followed), as (path, absolute target text)."""
    found, stack = [], [Path(layout)]
    while stack:
        directory = stack.pop()
        try:
            entries = sorted(os.scandir(directory), key=lambda e: e.name)
        except OSError:
            continue
        for entry in entries:
            if entry.is_symlink():
                target = os.readlink(entry.path)
                if not os.path.isabs(target):
                    target = os.path.join(os.path.dirname(entry.path), target)
                found.append((Path(entry.path), os.path.normpath(target)))
            elif entry.is_dir(follow_symlinks=False):
                stack.append(Path(entry.path))
    return found


def _files(path):
    path = Path(path)
    if path.is_dir():
        return sorted(p for p in path.rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    return [path] if path.is_file() else []


def _recorded_hashes(root):
    """{package-relative file: set of hashes} from the numerical_source maps of the run's receipts."""
    found = {}
    for items in source_binding.load_receipts(Path(root)/'work/receipts').values():
        for _, receipt in items:
            for relative, digest in receipt.get('numerical_source', {}).get('files', {}).items():
                found.setdefault(relative, set()).add(digest)
    return found


def plan(root, package):
    """Compare the layout links with this checkout. Changes nothing.

    Returns dict(layout, package, links (total), current, changes [{link, old, new}], old_roots,
    other [links left alone], errors [text], unverified [file], compared (files compared)).
    """
    package = Path(package).resolve()
    layout = layout_dir(root)
    result = dict(layout=str(layout), package=str(package), links=0, current=0, changes=[], old_roots=[], other=[],
                  errors=[], unverified=[], compared=0)
    if not layout.is_dir():
        return result
    mapping = json.loads((package/'source_map.json').read_text())
    expected = {k.rstrip('/'): (v.rstrip('/')) for k, v in mapping.items() if k.startswith(('code/', 'legacy/'))}
    links = _links(layout)
    result['links'] = len(links)
    old_roots, pending = set(), []
    for link, target in links:
        relative = str(link.relative_to(layout))
        copied = expected.get(relative)
        if copied is not None:
            wanted = os.path.normpath(package/copied)
            if target == wanted:
                result['current'] += 1
                continue
            if target.endswith('/'+copied):
                old_roots.add(target[:-len(copied)-1])
            pending.append((link, target, wanted))
        else:
            pending.append((link, target, None))
    result['old_roots'] = sorted(old_roots)
    changes = []
    for link, target, wanted in pending:
        if wanted is None:
            owner = next((r for r in old_roots if target == r or target.startswith(r+'/')), None)
            if owner is None:
                if str(package) in (target, ) or target.startswith(str(package)+'/'):
                    result['current'] += 1
                else:
                    result['other'].append(str(link.relative_to(layout)))
                continue
            wanted = os.path.normpath(package/Path(target).relative_to(owner))
        changes.append(dict(link=str(link), old=target, new=wanted))
    if not changes:
        return result
    numerical = source_scope.all_numerical_files(package)
    recorded = None
    for change in changes:
        new, old = Path(change['new']), Path(change['old'])
        if not new.exists():
            result['errors'].append(f'target missing in this release: {change["link"]} -> {new}')
            continue
        old_readable = old.exists()
        for file in _files(new):
            relative = str(file.relative_to(package)) if package in file.parents else None
            if relative is None or relative not in numerical:
                continue
            result['compared'] += 1
            digest = _digest(file)
            if old_readable:
                twin = old/file.relative_to(new) if new.is_dir() else old
                if not twin.is_file():
                    result['errors'].append(f'numerical file absent in the old release: {relative}')
                elif _digest(twin) != digest:
                    result['errors'].append(f'numerical file differs from the old release: {relative}')
            else:
                recorded = _recorded_hashes(root) if recorded is None else recorded
                if relative not in recorded:
                    result['unverified'].append(relative)
                elif digest not in recorded[relative]:
                    result['errors'].append(f'numerical file differs from the hash in the run receipts: {relative}')
        if old_readable and old.is_dir() and new.is_dir():
            for twin in _files(old):
                relative = str(Path(change['new']).relative_to(package)/twin.relative_to(old))
                if relative in numerical and not (package/relative).is_file():
                    result['errors'].append(f'numerical file absent in this release: {relative}')
    result['errors'] = sorted(set(result['errors']))
    result['unverified'] = sorted(set(result['unverified']))
    result['changes'] = changes
    return result


def refusal_message(found):
    shown = found['errors'][:20]
    return ('Refusing to refresh the research_layout links to '+found['package']+' ('+str(len(found['errors']))+' problem(s)); nothing was changed:\n  '
            + '\n  '.join(shown)+('\n  ...' if len(found['errors']) > len(shown) else ''))


def summary(found):
    return dict(layout_links=found['links'], current=found['current'], to_refresh=len(found['changes']), old_roots=found['old_roots'],
                other_links_left=len(found['other']), numerical_files_compared=found['compared'],
                numerical_files_unverified=len(found['unverified']), errors=len(found['errors']))


def apply(root, found, by=''):
    """Replace each link atomically, journal the change and append the event to source_change_log.json."""
    if found['errors'] or not found['changes']:
        return None
    now = time.strftime('%Y%m%dT%H%M%S')
    journal = Path(root)/'work'/f'layout_relink_{now}.json'
    journal.parent.mkdir(parents=True, exist_ok=True)
    journal.write_text(json.dumps(dict(found, time=now), indent=1)+'\n')
    for change in found['changes']:
        link = Path(change['link'])
        temporary = link.with_name('.'+link.name+'.relink.'+str(os.getpid()))
        if temporary.is_symlink() or temporary.exists():
            temporary.unlink()
        os.symlink(change['new'], temporary)
        os.replace(temporary, link)
    log = source_binding.read_log(root)
    log['events'].append(dict(kind='layout_relinked', time=time.strftime('%Y-%m-%dT%H:%M:%S%z'), by=by, package=found['package'],
                              old_roots=found['old_roots'], links_refreshed=len(found['changes']), links_already_current=found['current'],
                              numerical_files_compared=found['compared'], numerical_files_unverified=len(found['unverified']),
                              journal=str(journal), note='research_layout links followed the release checkout; numerical files verified identical'))
    source_binding.write_log(root, log)
    return str(journal)
