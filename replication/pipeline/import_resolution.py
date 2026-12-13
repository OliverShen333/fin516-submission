"""Static import resolution of every script the package runs.

A task runs `python <package>/<script>`, so `sys.path[0]` is the script directory; most scripts then insert the package
root in front (their header loads `config`). A sibling module that does `from pipeline import X` therefore gets the
repository package `pipeline/` and not the family file `pipeline.py` next to it. This module reproduces what Python does
for each entry script, without running anything:

* the initial path is the script directory; `sys.path.insert/append/[:0]=` statements are applied in source order
  (module level in execution order, function bodies after the module level);
* each `import X` / `from X import ...` of a local module is resolved against the current path, the module is loaded
  (recursively, once, like `sys.modules`), and its own path edits apply to the shared path;
* for every import of a top-level name the finding lists the file Python picks, every other local file with the same
  top-level name that the importing module could mean (a path entry, the directory of the importing file, the script
  directory), and the file the author most plausibly meant (the sibling in the importing file's directory, else the
  package root, else the resolved file).

Status `ok`: exactly one local file can carry the name. `conflict`: the resolved file differs from the intended one.
`ambiguous`: several local files carry the name on the path (the winner is decided by path order, not by the code).
`unresolved`: a local file of that name exists in the package but is not on the path of this script.
"""
import ast
import json
import os
import sys
from pathlib import Path

P = Path(__file__).resolve().parents[1]
STDLIB = set(sys.stdlib_module_names) | {'__future__'}
SKIP_DIRS = {'wheelhouse', '__pycache__', 'stored_results'}


REPO = Path('/<repo>')   # the research_layout root that config.resolve('repo', ...) names; mapped through source_map.json


class Resolver:
    def __init__(self, package):
        self.package = Path(package).resolve()
        try:
            self.source_map = json.loads((self.package / 'source_map.json').read_text())
        except (OSError, ValueError):
            self.source_map = {}
        self.index = {}   # top-level name -> set of local candidate paths anywhere below the package (info only)
        for file in self.package.rglob('*.py'):
            relative = file.relative_to(self.package)
            if relative.parts[0] in SKIP_DIRS or relative.parts[0] == 'tests':
                continue
            self.index.setdefault(file.stem if file.name != '__init__.py' else file.parent.name, set()).add(file)

    def layout_map(self):
        """What config.prepare_layout links into the layout: only the code/ and legacy/ entries of source_map.json
        (`paper` and `results` of the layout are links to the writable run directories, which hold no shipped files)."""
        return {k: v for k, v in self.source_map.items() if k.startswith(('code/', 'legacy/'))}

    def to_shipped(self, path):
        """A path below the layout root becomes the shipped file or directory the layout link points to (else stays virtual)."""
        path = Path(path)
        try:
            relative = path.relative_to(REPO).as_posix()
        except ValueError:
            return path
        best = None
        for key, copied in self.layout_map().items():
            if relative == key or relative.startswith(key + '/'):
                if best is None or len(key) > len(best[0]):
                    best = (key, copied)
        if best is None:
            return path
        return self.package / best[1] / relative[len(best[0]):].lstrip('/')

    def candidate(self, directory, name):
        directory = self.to_shipped(directory)
        if directory == REPO or str(directory).startswith(str(REPO) + '/'):
            relative = directory.relative_to(REPO).as_posix() if directory != REPO else ''
            for suffix in ('.py', ''):
                key = (relative + '/' if relative else '') + name + suffix
                copied = self.layout_map().get(key)
                if copied:
                    file = self.package / copied
                    if suffix == '.py' and file.is_file():
                        return file
                    if suffix == '' and (file / '__init__.py').is_file():
                        return file / '__init__.py'
            return None
        file = directory / (name + '.py')
        if file.is_file():
            return file
        init = directory / name / '__init__.py'
        if init.is_file():
            return init
        return None


def parse(file):
    try:
        return ast.parse(Path(file).read_text())
    except (OSError, SyntaxError, ValueError):
        return None


class Simulation:
    def __init__(self, package, entry):
        self.package = Path(package).resolve()
        self.resolver = Resolver(self.package)
        self.entry = (self.package / entry).resolve()
        self.path = [self.entry.parent]
        self.modules = {}      # name -> file (sys.modules)
        self.findings = []
        self.dynamic = []
        self.unresolved_paths = []
        self.loading = set()
        self.added = {}
        self.envs = {}
        self.optional = 0

    # ---- path expressions -------------------------------------------------------------------------------------------
    def value(self, node, file, env):
        """Evaluate a path-like expression to a Path (or str); None when it cannot be resolved statically."""
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return node.value
        if isinstance(node, ast.Name):
            if node.id == '__file__':
                return Path(file)
            return env.get(node.id)
        if isinstance(node, ast.Call):
            name = ast.unparse(node.func)
            args = [self.value(a, file, env) for a in node.args]
            if name.endswith('config.resolve') and len(node.args) >= 1 and isinstance(node.args[0], ast.Constant):
                suffix = args[1] if len(args) > 1 and args[1] is not None else ''
                if node.args[0].value == 'repo':
                    return REPO / suffix if suffix else REPO
                if node.args[0].value == 'legacy':
                    return REPO / 'legacy' / suffix if suffix else REPO / 'legacy'
                if node.args[0].value == 'package':
                    return self.package / suffix if suffix else self.package
                return None
            if name.endswith('Path') and args and args[0] is not None:
                return Path(args[0])
            if name in ('str', 'os.fspath', 'os.path.abspath', 'os.path.realpath', 'os.path.normpath') and args and args[0] is not None:
                return Path(args[0]) if not isinstance(args[0], str) else args[0]
            if name == 'os.path.dirname' and args and args[0] is not None:
                return Path(args[0]).parent
            if name == 'os.path.join' and args and all(a is not None for a in args):
                return Path(*[str(a) for a in args])
            if isinstance(node.func, ast.Attribute) and node.func.attr in ('resolve', 'absolute', 'expanduser'):
                return self.value(node.func.value, file, env)
            if isinstance(node.func, ast.Name) and node.func.id == 'next' and node.args and isinstance(node.args[0], ast.GeneratorExp):
                generator = node.args[0]
                source = self.value(generator.generators[0].iter, file, env) if not isinstance(generator.generators[0].iter, ast.Attribute) else None
                text = ast.unparse(generator)
                if 'parents' in text and 'config.py' in text:      # the header idiom: the first parent holding config.py
                    for parent in Path(file).resolve().parents:
                        if (parent / 'config.py').is_file():
                            return parent
                return None
            return None
        if isinstance(node, ast.Attribute):
            text = ast.unparse(node)
            if text.endswith('config.PACKAGE_DIR'):
                return self.package
            if text.endswith('config.REPO_DIR'):
                return REPO
            base = self.value(node.value, file, env)
            if base is None:
                return None
            if node.attr == 'parent':
                return Path(base).parent
            if node.attr == 'parents':
                return list(Path(base).parents)
            return None
        if isinstance(node, ast.Subscript):
            base = self.value(node.value, file, env)
            index = node.slice
            if isinstance(base, list) and isinstance(index, ast.Constant) and isinstance(index.value, int):
                try:
                    return base[index.value]
                except IndexError:
                    return None
            return None
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            left, right = self.value(node.left, file, env), self.value(node.right, file, env)
            if left is not None and right is not None:
                return Path(left) / str(right)
            return None
        if isinstance(node, ast.JoinedStr):
            parts = []
            for piece in node.values:
                if isinstance(piece, ast.Constant):
                    parts.append(str(piece.value))
                elif isinstance(piece, ast.FormattedValue):
                    inner = self.value(piece.value, file, env)
                    if inner is None:
                        return None
                    parts.append(str(inner))
            return ''.join(parts)
        return None

    def edit_path(self, statement, file, env, aliases):
        """Apply a sys.path edit; returns True when the statement was one."""
        def is_sys_path(node):
            text = ast.unparse(node)
            return text in {a + '.path' for a in aliases}
        call = statement.value if isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Call) else None
        if call is not None and isinstance(call.func, ast.Attribute) and is_sys_path(call.func.value):
            method = call.func.attr
            if method in ('insert', 'append') and call.args:
                target = call.args[-1]
                resolved = self.value(target, file, env)
                if resolved is None or isinstance(resolved, list):
                    self.unresolved_paths.append((str(file), ast.unparse(target)))
                    return True
                entry = Path(resolved)
                self.added.setdefault(str(file), []).append(entry)
                if method == 'insert':
                    position = call.args[0].value if isinstance(call.args[0], ast.Constant) else 0
                    self.path.insert(position if position >= 0 else len(self.path) + position + 1, entry)
                else:
                    self.path.append(entry)
                return True
        if isinstance(statement, ast.Assign) and len(statement.targets) == 1:
            target = statement.targets[0]
            if isinstance(target, ast.Subscript) and is_sys_path(target.value) and isinstance(target.slice, ast.Slice)\
                    and isinstance(statement.value, (ast.List, ast.Tuple)):
                added = [self.value(e, file, env) for e in statement.value.elts]
                if all(a is not None for a in added):
                    self.added.setdefault(str(file), []).extend(Path(a) for a in added)
                    self.path[:0] = [Path(a) for a in added]
                else:
                    self.unresolved_paths.append((str(file), ast.unparse(statement.value)))
                return True
        return False

    # ---- imports ------------------------------------------------------------------------------------------------------
    def on_path(self, name):
        found = []
        for entry in self.path:
            file = self.resolver.candidate(entry, name)
            if file is not None and file not in found:
                found.append(file)
        return found

    def record(self, importer, name, resolved, line, scope, optional=False, dotted=None, wanted=None, stale=None):
        candidates = self.on_path(name)
        siblings = []
        sibling = self.resolver.candidate(Path(importer).parent, name)
        if sibling is not None:
            siblings.append(sibling)
        script_sibling = self.resolver.candidate(self.entry.parent, name)
        if script_sibling is not None:
            siblings.append(script_sibling)
        every = []
        for file in candidates + siblings + ([stale] if stale else []):
            if file not in every:
                every.append(file)
        root_file = self.resolver.candidate(self.package, name)
        own_insert = None
        for entry in reversed(self.added.get(str(Path(importer)), [])):
            found_here = self.resolver.candidate(entry, name)
            if found_here is not None and found_here != root_file:
                own_insert = found_here
                break
        if dotted and '.' in dotted:
            # a dotted import names a submodule: only a package that has it can be meant
            providers = [f for f in every if self.has_submodule(f, dotted)]
            intended = providers[0] if providers else (wanted or resolved)
        elif own_insert:
            intended = own_insert
        elif sibling is not None:
            intended = sibling
        elif root_file is not None and root_file in candidates:
            intended = root_file
        else:
            intended = resolved
        elsewhere = [f for f in self.resolver.index.get(name, ()) if f not in every]
        status = 'ok'
        if resolved is None:
            if elsewhere and name not in STDLIB and not optional:
                status = 'unresolved'
            else:
                return
        elif stale is not None:
            status = 'conflict'
        elif dotted and '.' in dotted and not self.has_submodule(resolved, dotted):
            status = 'conflict'
        elif resolved != intended:
            status = 'conflict'
        elif len(every) > 1:
            status = 'ambiguous'
        if status == 'ok' and name in STDLIB:
            status = 'shadows_stdlib'
        self.findings.append(dict(entry=str(self.entry.relative_to(self.package)),
                                  importer=self._rel(importer), line=line, module=dotted or name, scope=scope,
                                  resolved=self._rel(resolved), intended=self._rel(intended), candidates=[self._rel(f) for f in every],
                                  status=status, kind=self.kind(every, resolved)))

    def kind(self, every, resolved):
        """`root`: a candidate is a top-level file or the pipeline package of the package root (the path order changed against the
        private original, which had no package root on the path); `inherited`: only family and code directories compete."""
        for file in list(every) + [resolved]:
            if file is None:
                continue
            try:
                parts = Path(file).resolve().relative_to(self.package).parts
            except ValueError:
                continue
            if len(parts) == 1 or parts[0] == 'pipeline':
                return 'root'
        return 'inherited'

    def _inside(self, path):
        try:
            Path(path).resolve().relative_to(self.package)
            return True
        except ValueError:
            return False

    def _rel(self, file):
        if file is None:
            return None
        try:
            return str(Path(file).resolve().relative_to(self.package))
        except ValueError:
            return str(file)

    def has_submodule(self, file, dotted):
        """Does the resolved top-level file provide every further component of a dotted import?"""
        file = Path(file)
        parts = dotted.split('.')[1:]
        if not parts:
            return True
        if file.name != '__init__.py':
            return False
        return self.resolver.candidate(file.parent, parts[0]) is not None or (file.parent / parts[0]).is_dir()

    def import_name(self, importer, name, line, scope, optional=False):
        """Resolve a top-level import; load the module when it is local. Returns the resolved file or None."""
        top = name.split('.')[0]
        found = self.on_path(top)
        if '.' in name:
            providing = [f for f in found if self.has_submodule(f, name)]
        else:
            providing = found
        cached = self.modules.get(top)
        resolved = (providing or found or [None])[0] if '.' in name else (found[0] if found else None)
        if '.' in name and found and not providing:
            resolved = found[0]
            self.record(importer, top, resolved, line, scope, optional, dotted=name, wanted=None)
            return resolved
        if cached is not None and resolved is not None and cached != resolved:
            # sys.modules hands out the first module that was loaded; the path would now give another one
            self.record(importer, top, cached, line, scope, optional, dotted=name, stale=resolved)
            return cached
        if cached is not None:
            resolved = cached
        if top in STDLIB and resolved is None:
            return None
        self.record(importer, top, resolved, line, scope, optional, dotted=name, wanted=providing[0] if providing and '.' in name else None)
        if resolved is not None and top not in self.modules:
            self.modules[top] = resolved
            self.load(resolved, top)
        return resolved

    # ---- execution ------------------------------------------------------------------------------------------------------
    def load(self, file, name):
        file = Path(file)
        if file in self.loading:
            return
        tree = parse(file)
        if tree is None:
            return
        self.loading.add(file)
        main = name == '__main__'
        env, aliases, deferred = {}, {'sys'}, []
        self.envs[file] = env
        self.run_body(tree.body, file, env, aliases, deferred, main, scope='module')
        for function in deferred:
            self.run_body(function.body, file, dict(env), aliases, [], main, scope='function ' + function.name)
        self.loading.discard(file)

    def run_body(self, body, file, env, aliases, deferred, main, scope):
        for statement in body:
            self.statement(statement, file, env, aliases, deferred, main, scope)

    def statement(self, statement, file, env, aliases, deferred, main, scope):
        if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)):
            deferred.append(statement)
            return
        if isinstance(statement, ast.ClassDef):
            self.run_body(statement.body, file, env, aliases, deferred, main, scope)
            return
        if isinstance(statement, ast.Import):
            for alias in statement.names:
                if alias.name == 'sys':
                    aliases.add(alias.asname or 'sys')
                self.import_name(file, alias.name, statement.lineno, scope, bool(self.optional))
            return
        if isinstance(statement, ast.ImportFrom):
            if statement.level:
                return
            if statement.module:
                resolved = self.import_name(file, statement.module, statement.lineno, scope, bool(self.optional))
                module_env = self.envs.get(resolved) if resolved is not None and '.' not in statement.module else None
                if module_env is not None:
                    for alias in statement.names:
                        if alias.name == '*':
                            env.update(module_env)
                        elif alias.name in module_env:
                            env[alias.asname or alias.name] = module_env[alias.name]
            return
        if self.edit_path(statement, file, env, aliases):
            return
        if isinstance(statement, ast.Assign) and len(statement.targets) == 1 and isinstance(statement.targets[0], ast.Name):
            computed = self.value(statement.value, file, env)
            if computed is not None:
                env[statement.targets[0].id] = computed
        if isinstance(statement, ast.If):
            text = ast.unparse(statement.test)
            if '__name__' in text and '__main__' in text and '==' in text:
                if main:
                    self.run_body(statement.body, file, env, aliases, deferred, main, scope)
                return
            self.run_body(statement.body, file, env, aliases, deferred, main, scope)
            self.run_body(statement.orelse, file, env, aliases, deferred, main, scope)
            return
        if isinstance(statement, ast.Try):
            guarded = any(h.type is None or any(n in ast.unparse(h.type) for n in ('ImportError', 'ModuleNotFoundError', 'Exception'))
                          for h in statement.handlers)
            self.optional += guarded
            self.run_body(statement.body, file, env, aliases, deferred, main, scope)
            for handler in statement.handlers:
                self.run_body(handler.body, file, env, aliases, deferred, main, scope)
            self.optional -= guarded
            self.run_body(statement.orelse, file, env, aliases, deferred, main, scope)
            self.run_body(statement.finalbody, file, env, aliases, deferred, main, scope)
        elif isinstance(statement, (ast.With, ast.For, ast.While)):
            if isinstance(statement, ast.For) and isinstance(statement.target, ast.Name):
                iterated = self.value(statement.iter, file, env)
                if isinstance(iterated, list) and iterated:
                    chosen = iterated[0]
                    if 'config.py' in ast.unparse(statement):
                        chosen = next((q for q in iterated if (Path(q) / 'config.py').is_file()), chosen)
                    env[statement.target.id] = chosen
            self.run_body(statement.body, file, env, aliases, deferred, main, scope)
            self.run_body(getattr(statement, 'orelse', []) or [], file, env, aliases, deferred, main, scope)
        for node in ast.walk(statement):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in ('import_module', 'run_path', 'run_module', 'spec_from_file_location'):
                self.dynamic.append((str(file), node.lineno, node.func.attr))

    def run(self):
        self.modules['__main__'] = self.entry
        self.load(self.entry, '__main__')
        return self.findings


def entry_scripts(package=P):
    """Every script the package runs as a separate process: task commands, internal commands, dispatched steps, launcher scripts."""
    package = Path(package).resolve()
    sys.path.insert(0, str(package / 'pipeline'))
    import path_preflight as pp
    _graph, plan = pp.plan_tasks(package)
    scripts = {}
    for task in plan:
        for command in task['commands']:
            scripts.setdefault(command[0], set()).add(task['stage'])
    for stage, items in pp.INTERNAL_COMMANDS.items():
        for item in items:
            scripts.setdefault(item[0], set()).add(stage)
    for (script, _mode), steps in pp.DISPATCHED_MODES.items():
        for step in steps:
            scripts.setdefault(step, set()).add('cumret')
    pending = list(scripts)
    while pending:
        script = pending.pop()
        for step in pp.dispatched_scripts(package, script):
            if step not in scripts:
                scripts[step] = {'dispatched'}
                pending.append(step)
    for item in pp.PAPER_BUILD_SCRIPTS and sorted((package / pp.PAPER_BUILD_SCRIPTS).glob('*.py')):
        scripts.setdefault(str(item.relative_to(package)), set()).add('A')
    for item in sorted((package / 'pipeline').glob('*.py')):
        scripts.setdefault(str(item.relative_to(package)), set()).add('launcher')
    for name in ('rebuild.py', 'recompute_ledger.py', 'compare_results.py', 'compare_paper_build.py', 'check_package.py'):
        scripts.setdefault(name, set()).add('root')
    return {k: sorted(v) for k, v in sorted(scripts.items()) if (package / k).is_file()}


def analyse(package=P, entries=None):
    entries = entries or entry_scripts(package)
    findings, dynamic, unresolved = [], [], []
    for script, stages in entries.items():
        simulation = Simulation(package, script)
        for item in simulation.run():
            item['stages'] = stages
            findings.append(item)
        dynamic += [(script,) + d for d in simulation.dynamic]
        unresolved += [(script,) + u for u in simulation.unresolved_paths]
    return findings, dynamic, unresolved


def problems(findings):
    seen, out = set(), []
    for item in findings:
        if item['status'] in ('conflict', 'ambiguous', 'unresolved', 'shadows_stdlib'):
            key = (item['entry'], item['importer'], item['module'], item['status'])
            if key not in seen:
                seen.add(key)
                out.append(item)
    return out


REVIEWED_FILE = 'pipeline/import_resolution_reviewed.json'


def load_reviewed(package=P):
    path = Path(package) / REVIEWED_FILE
    if not path.is_file():
        return []
    return json.loads(path.read_text())['reviewed']


def finding_key(item):
    return (item['importer'], item['module'], item['status'], item['resolved'])


def unreviewed(findings, package=P):
    """Problems that are not in the reviewed list (a reviewed entry is one a person read and decided is harmless)."""
    allowed = {(r['importer'], r['module'], r['status'], r['resolved']) for r in load_reviewed(package)}
    out, seen = [], set()
    for item in problems(findings):
        key = finding_key(item)
        if key not in allowed and key not in seen:
            seen.add(key)
            out.append(item)
    return out


def describe(item):
    return (f"{item['status']}: {item['importer']}:{item['line']} `import {item['module']}` resolves to {item['resolved']} "
            f"(intended {item['intended']}; files competing for the name: {', '.join(item['candidates'])}; "
            f"reached from {item['entry']}, stage(s) {', '.join(item['stages'])})")


def static_errors(package=P):
    """Errors for the static gate: any import whose file is decided by path order or differs from the intended file, and any
    reviewed entry that no longer matches a finding (a stale reviewed list would hide the next collision)."""
    findings, _dynamic, _unevaluated = analyse(package)
    errors = [describe(item) for item in unreviewed(findings, package)]
    current = {finding_key(i) for i in problems(findings)}
    for entry in load_reviewed(package):
        if (entry['importer'], entry['module'], entry['status'], entry['resolved']) not in current:
            errors.append(f"Reviewed import entry no longer matches a finding, remove it from {REVIEWED_FILE}: {entry['importer']} {entry['module']}")
    return errors


def launch_findings(package, pending_stages):
    """Unreviewed problems of the entry scripts that a pending stage runs (the launcher refuses before any submission)."""
    entries = {k: v for k, v in entry_scripts(package).items() if set(v) & set(pending_stages)}
    findings, _d, _u = analyse(package, entries)
    return unreviewed(findings, package)


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--package', default=str(P))
    parser.add_argument('--json')
    args = parser.parse_args(argv)
    findings, dynamic, unresolved = analyse(args.package)
    bad = unreviewed(findings, args.package)
    print(f'{len(findings)} import resolutions, {len(bad)} problems; {len(dynamic)} dynamic loads, {len(unresolved)} unevaluated path edits')
    for item in bad:
        print(f"{item['status']}: {item['entry']} <- {item['importer']}:{item['line']} import {item['module']} resolved {item['resolved']} intended {item['intended']} candidates {item['candidates']}")
    if args.json:
        Path(args.json).write_text(json.dumps(dict(findings=findings, problems=bad, dynamic=dynamic, unresolved_paths=unresolved), indent=1))
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
