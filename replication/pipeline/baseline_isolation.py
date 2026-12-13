"""Check stage source scopes and statically resolved paths against baseline isolation."""
import ast
from fnmatch import fnmatchcase
import json
from pathlib import Path
import posixpath

import path_preflight
import source_scope

# Match the production wrapper's release-relative paths. The integration test
# compares these constants with the deployed acceptance checker.
DENY_DIRS = {
    'replication/stored_results',
    'replication/paper/ledger',
    'replication/paper/tables',
    'replication/paper/figures',
    'paper/build',
}
DENY_FILES = {
    'replication/paper/ledger_ci_macros.tex',
    'replication/ledger_numeric_reference.json',
    'replication/numeric_reconciliation.json',
    'docs/replication_comparison.json',
}
COMPARISON_SCOPE_BASELINE = 'replication/stored_results'
COMPARISON_READS = (COMPARISON_SCOPE_BASELINE, 'paper/build/main.pdf',
                    # The informational paper-precision layer compares the delivered paper assets with the rebuilt ones.
                    'replication/paper/ledger', 'replication/paper/tables', 'replication/paper/figures',
                    'replication/paper/ledger_ci_macros.tex')


def policy_errors(acceptance_checker):
    """Compare against the deployed checker without importing it."""
    tree = ast.parse(Path(acceptance_checker).read_text())
    names = {'DENY_DIRS': DENY_DIRS, 'DENY_FILES': DENY_FILES, 'BASELINE_STAGES': {'comparison'}}
    actual = {name.id: set(ast.literal_eval(node.value))
              for node in tree.body if isinstance(node, ast.Assign)
              for name in node.targets if isinstance(name, ast.Name) and name.id in names}
    return [f'Baseline isolation gate differs from the acceptance checker: {key}'
            for key, value in names.items() if actual.get(key) != value]


def under(path, directory):
    return path == directory or path.startswith(directory + '/')


def denied(path):
    return path in DENY_FILES or any(under(path, directory) for directory in DENY_DIRS)


def denied_pattern(path):
    if denied(path):
        return True
    # Resolve wildcard reads conservatively, including a recursive glob whose
    # fixed prefix is above a hidden tree.
    if not any(char in path for char in '*?['):
        return False
    if any(fnmatchcase(file, path) for file in DENY_FILES):
        return True
    components = path.split('/')
    for directory in DENY_DIRS:
        parts = directory.split('/')
        if all(fnmatchcase(part, glob) or glob == '**'
               for part, glob in zip(parts, components)):
            return True
    return False


RUN_ROOTS = {'run': '', **{name: name for name in ('data', 'results', 'work', 'paper')}}


def read_path(pattern, source_map):
    if pattern == '{package}' or pattern.startswith('{package}/'):
        return posixpath.normpath(pattern.replace('{package}', 'replication', 1))
    if pattern.startswith(('{code}/', '{legacy}/')):
        name = pattern.replace('{code}', 'code', 1).replace('{legacy}', 'legacy', 1)
        target = source_map.get(name)
        if target:
            return posixpath.normpath('replication/' + target)
    return None


# config.py links every source_map target into the research layout and tests it
# with is_dir(). The static scan cannot enumerate that many entries, so it sees
# one wildcard name below the package. The gate checks the targets themselves.
LINK_LOOP = ('config.py', '{package}/*')


def output_path(pattern):
    root, _, suffix = pattern.partition('/')
    return posixpath.join(RUN_ROOTS.get(root.strip('{}'), ''), suffix)


def check(package=source_scope.P, analysis=None):
    """Inspect every stage in the real plan and report scope/read/output conflicts."""
    package = Path(package).resolve()
    spec = source_scope.scopes(package)
    analysis = path_preflight.analyse(package, expand=True, package_paths=True) if analysis is None else analysis
    source_map = json.loads((package / 'source_map.json').read_text())
    commands = {stage: set() for stage in analysis['graph']['stages']}
    for stage in spec['stages']:
        commands.setdefault(stage, set())
    outputs = {stage: set() for stage in commands}
    for task in analysis['plan']:
        stage = task['stage']
        commands[stage].update(analysis['scripts_of'](task))
        for target in task.get('parents', []) + task.get('outputs', []):
            outputs[stage].add(output_path(path_preflight.rooted_pattern(target)))

    errors = set()
    for original, target in source_map.items():
        path = posixpath.normpath('replication/' + target)
        if denied(path):
            errors.add(f'source_map entry {original} links denied baseline {path}')
    for stage, scripts in commands.items():
        files = source_scope.scope_files(stage, package)
        roots = spec['shared'] + spec['stages'].get(stage, [])
        scope = set(files) | set(roots)
        for relative in scope:
            resolved = (package / relative).resolve()
            if not resolved.is_relative_to(package):
                errors.add(f'{stage}: numerical scope escapes the package at {relative}')
                continue
            path = resolved.relative_to(package.parent).as_posix()
            allowed = stage == 'comparison' and under(path, COMPARISON_SCOPE_BASELINE)
            if denied(path) and not allowed:
                errors.add(f'{stage}: numerical scope includes denied baseline {path}')
            if any(under(relative, target) for target in outputs[stage]):
                errors.add(f'{stage}: numerical scope includes its own output {relative}')

        for script in scripts:
            for op in analysis['script_ops'][script]:
                path = read_path(op['path'], source_map)
                if path is None:
                    continue
                if (op['file'], op['path']) == LINK_LOOP and op['kind'] == 'read':
                    continue
                if op['kind'] == 'read':
                    allowed = stage == 'comparison' and any(under(path, target) for target in COMPARISON_READS)
                    if denied_pattern(path) and not allowed:
                        errors.add(f"{stage}: {op['file']}:{op['line']} reads denied baseline {path}")
                elif op['kind'] == 'write':
                    for relative in scope:
                        if fnmatchcase('replication/' + relative, path):
                            errors.add(f'{stage}: numerical scope includes its own output {relative}')
    if 'prune' in commands:
        target = '{work}/prune.json'
        for relative in spec['shared'] + spec['stages']['prune']:
            if under(relative, output_path(target)):
                errors.add(f'prune: numerical scope includes its own output {relative}')
        scanner = path_preflight.Scanner(package, cli={'run_root': '{run}'}, package_paths=True)
        for op in path_preflight.scan_script(scanner, 'pipeline/prune.py'):
            path = read_path(op['path'], source_map)
            if op['kind'] == 'read' and path and denied_pattern(path):
                errors.add(f"prune: {op['file']}:{op['line']} reads denied baseline {path}")
    return sorted(errors)
