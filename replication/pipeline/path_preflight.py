"""Launcher-side path preflight: every directory a task writes into must be declared or created.

A task of the planned graph runs a few scripts. This module reads those scripts (and the modules
they import from the package) with the `ast` module, never runs them, and works out in plain
words which directories each script writes into, creates, or reads from. It then checks, per task:

* WRITE   every directory that receives a file (to_parquet, to_csv, write_text, open(..., 'w'),
          np.save, savefig, shutil copy or move, rename, symlink) must exist when the task starts:
          it is a declared `parents` entry of the stage (or an ancestor of one, or one of the child
          directories the S1/S2 wrapper creates under a parent), or it is created by an mkdir in
          one of the task's own scripts, or it is created by a task that runs earlier in the plan
          (an earlier task of the same stage, or a task of a stage this stage depends on).
          Anything else is an UNDECLARED WRITE and the launch is refused.
* READ    a path a script reads should be written, created or declared by an earlier task, or exist
          in the run (checked only when a run root is given). This part only reports; reading can
          depend on input data that the plan does not describe.

Paths are kept symbolic ({data}, {results}, {paper}, {work}, {repo}, {run}) with `*` for any part the
code computes at run time (a month, a loop variable). A `*` matches any one path segment on either
side, so the check can only miss a mistake, never invent one from a wildcard. The scan follows module
constants, f-strings, Path joins, `.parent`, small helper functions and `from module import name`.

Rule for a deliberate defensive mkdir in a script: it makes the directory appear in the "created by
own script" set, so the check would pass; therefore a writer must create at most the directory it
owns with `mkdir(exist_ok=True)` (no `parents=True`), and the directory must also be declared in the
stage parents. `declared_only=True` ignores the scripts' own mkdir calls and requires declaration.
"""
import ast
import fnmatch
import json
import re
from pathlib import Path

P = Path(__file__).resolve().parents[1]

ROOT_KINDS = ('data', 'results', 'paper', 'work', 'repo', 'package', 'raw', 'user', 'legacy', 'run', 'code')
CHILD_DIRECTORIES = ('tables', 'parts', 'checks', 'qc', 'report', 'logs', 'monthly', 'predictions')
LAUNCHER_STAGES = ('S1', 'S2')  # their wrapper creates CHILD_DIRECTORIES below every parent
SKIP_PARENT_STAGES = ('L', 'A')  # their wrapper does not create the declared parents
BASE_DIRECTORIES = ('{work}/logs', '{work}/tasks', '{work}/receipts', '{work}/failures', '{work}/task-locks',
                    '{data}/manifests', '{data}/derived', '{results}', '{paper}', '{repo}', '{work}', '{data}')
UNKNOWN = '*'
CAP = 24


class PathValue:
    """A symbolic path string such as '{data}/derived/signal_dataset_v1/wf_v32_sensitivity'."""
    __slots__ = ('text',)

    def __init__(self, text):
        self.text = normalise(text)

    def __repr__(self):
        return 'Path(' + self.text + ')'

    def __eq__(self, other):
        return isinstance(other, PathValue) and self.text == other.text

    def __hash__(self):
        return hash(self.text)


class ListValue:
    """A literal list or tuple: every item that any element can take (for `for x in names` loops)."""

    def __init__(self, items):
        self.items = items

    def __eq__(self, other):
        return isinstance(other, ListValue) and self.items == other.items

    def __hash__(self):
        return hash(tuple(map(repr, self.items)))


class ModuleValue:
    def __init__(self, info):
        self.info = info


class SpecValue:
    def __init__(self, text):
        self.text = text


def normalise(text):
    text = re.sub(r'/+', '/', str(text))
    for kind in ('results', 'paper', 'code', 'legacy'):
        text = re.sub(r'^\{repo\}/' + kind + r'(?=/|$)', '{' + kind + '}', text)
    for kind in ('data', 'results', 'paper', 'work'):
        text = re.sub(r'^\{run\}/' + kind + r'(?=/|$)', '{' + kind + '}', text)
    text = re.sub(r'/\./', '/', text)
    parts = []
    for part in text.split('/'):
        if part == '..' and parts and parts[-1] not in ('', UNKNOWN) and not parts[-1].startswith('{'):
            parts.pop()
        elif part not in ('.',):
            parts.append(part)
    text = '/'.join(parts)
    return text.rstrip('/') if len(text) > 1 else text


def segments(text):
    return [s for s in normalise(text).split('/') if s != '']


def seg_match(a, b):
    if a == UNKNOWN or b == UNKNOWN:
        return True
    if '*' in a or '*' in b:
        return bool(re.fullmatch(re.escape(a).replace(r'\*', '.*'), b)) or bool(re.fullmatch(re.escape(b).replace(r'\*', '.*'), a))
    return a == b


def same_dir(a, b):
    x, y = segments(a), segments(b)
    return len(x) == len(y) and all(seg_match(p, q) for p, q in zip(x, y))


def is_within(path, ancestor):
    """True when `path` equals or lies below `ancestor` (wildcard-aware)."""
    x, y = segments(path), segments(ancestor)
    return len(x) >= len(y) and all(seg_match(p, q) for p, q in zip(x, y))


def parent_of(text):
    s = segments(text)
    return '/'.join(s[:-1]) if len(s) > 1 else ''


def has_known_root(text):
    return normalise(text).startswith('{')


# ---------------------------------------------------------------- evaluation of path expressions

def order_key(node):
    """Source order of statements, comprehension clauses included (they carry no position of their own)."""
    source = node if hasattr(node, 'lineno') else node.iter
    return (source.lineno, source.col_offset)


class Module:
    """One parsed package module: constants, functions, imports (evaluated lazily and cached)."""

    def __init__(self, scanner, path):
        self.scanner = scanner
        self.path = Path(path)
        self.relative = str(self.path.relative_to(scanner.package)) if scanner.package in self.path.parents else str(path)
        self.tree = ast.parse(self.path.read_text())
        self.functions = {n.name: n for n in ast.walk(self.tree) if isinstance(n, ast.FunctionDef)}
        self.env = {}
        self.search = [self.path.parent]
        self.ready = False
        self.busy = False

    def prepare(self):
        if self.ready or self.busy:
            return
        self.busy = True
        for node in sorted((n for n in ast.walk(self.tree) if isinstance(n, (ast.Assign, ast.AugAssign, ast.Import, ast.ImportFrom, ast.Expr, ast.For, ast.comprehension))
                            and not self.inside_function(n)), key=order_key):
            self.scanner.statement(self, node, self.env, None)
        self.busy = False
        self.ready = True

    def inside_function(self, node):
        return any(isinstance(p, (ast.FunctionDef, ast.AsyncFunctionDef)) for p in self.parents_of(node))

    def parents_of(self, node):
        if not hasattr(self, '_parents'):
            self._parents = {}
            for parent in ast.walk(self.tree):
                for child in ast.iter_child_nodes(parent):
                    self._parents[child] = parent
        chain, current = [], node
        while current in self._parents:
            current = self._parents[current]
            chain.append(current)
        return chain


class Scanner:
    def __init__(self, package=P, cli=None, roots=None, package_paths=False):
        self.package = Path(package).resolve()
        self.package_paths = package_paths
        self.roots = dict(roots or {})  # symbolic root replacements, e.g. {'{paper}': '{run}/render/paper'} (stage A)
        self.cli = dict(cli or {})  # command-line options of the script being scanned: {'out': '{results}/ledger'}
        self.modules = {}
        mapping = json.loads((self.package / 'source_map.json').read_text())
        self.mapped = {k: v for k, v in mapping.items() if k.startswith(('code/', 'legacy/'))}
        self.depth = 0

    # -- modules
    def load(self, path):
        path = Path(path).resolve()
        if path not in self.modules:
            try:
                self.modules[path] = Module(self, path)
            except (SyntaxError, UnicodeDecodeError, OSError):
                self.modules[path] = None
        module = self.modules[path]
        if module:
            module.prepare()
        return module

    def package_file(self, text):
        """Package file behind a symbolic code path such as {code}/delay23/common.py."""
        s = normalise(text)
        if not s.startswith('{code}/'):
            return None
        key = 'code/' + s[len('{code}/'):]
        return self.package / self.mapped[key] if key in self.mapped else None

    def package_dir(self, text):
        s = normalise(text)
        if not s.startswith('{code}/'):
            return None
        directory = 'code/' + s[len('{code}/'):].rstrip('/') + '/'
        for original, copied in self.mapped.items():
            if original.startswith(directory):
                relative = Path(original).relative_to(directory.rstrip('/'))
                return (self.package / copied).parents[len(relative.parts) - 1]
        return None

    def find_module(self, module, name):
        parts = name.split('.')
        candidates = list(module.search) + [self.package, self.package / 'pipeline', self.package.parent]
        for base in candidates:
            for candidate in (Path(base).joinpath(*parts).with_suffix('.py'), Path(base).joinpath(*parts, '__init__.py')):
                if candidate.is_file() and self.package in candidate.resolve().parents:
                    return candidate
        return None

    # -- expressions
    def values(self, module, node, env, depth=0):
        """List of possible values (PathValue, str, int, ModuleValue, SpecValue, UNKNOWN)."""
        result = self._values(module, node, env, depth)
        out = []
        for value in result:
            if value not in out:
                out.append(value)
        return out[:CAP] or [UNKNOWN]

    def root(self, symbol):
        return self.roots.get(symbol, symbol)

    def text(self, value):
        if isinstance(value, PathValue):
            return value.text
        if isinstance(value, (str, int, float)):
            return str(value)
        return UNKNOWN

    def _values(self, module, node, env, depth):
        if depth > 8:
            return [UNKNOWN]
        recurse = lambda n: self.values(module, n, env, depth + 1)
        if isinstance(node, ast.Constant):
            return [node.value if isinstance(node.value, (str, int, float)) else UNKNOWN]
        if isinstance(node, ast.JoinedStr):
            parts = [['']]
            result = ['']
            for piece in node.values:
                options = [piece.value] if isinstance(piece, ast.Constant) else [self.text(v) for v in recurse(piece.value)]
                result = [a + b for a in result for b in options][:CAP]
            return result
        if isinstance(node, ast.Name):
            if node.id == '__file__' and self.package_paths:
                return [PathValue('{package}/' + module.relative)]
            if node.id in env:
                return list(env[node.id])
            if node.id in module.env:
                return list(module.env[node.id])
            if node.id in self.cli:
                return [PathValue(self.cli[node.id])]
            return [UNKNOWN]
        if isinstance(node, ast.Attribute):
            return self.attribute(module, node, env, depth)
        if isinstance(node, ast.BinOp):
            left, right = recurse(node.left), recurse(node.right)
            if isinstance(node.op, ast.Div):
                out = []
                for a in left:
                    for b in right:
                        if isinstance(a, PathValue):
                            piece = self.text(b)
                            out.append(PathValue(piece) if piece.startswith('/') else PathValue(a.text + '/' + piece))
                        elif isinstance(a, str) and isinstance(b, (str, PathValue)):
                            out.append(a + '/' + self.text(b))
                        else:
                            out.append(UNKNOWN)
                return out[:CAP]
            if isinstance(node.op, ast.Add):
                out = []
                for a in left:
                    for b in right:
                        if isinstance(a, PathValue) and False:
                            pass
                        elif isinstance(a, (str, int)) and isinstance(b, (str, int)):
                            out.append(str(a) + str(b) if isinstance(a, str) or isinstance(b, str) else a + b)
                        elif isinstance(a, str) or isinstance(b, str):
                            out.append(self.text(a) + self.text(b))
                        else:
                            out.append(UNKNOWN)
                return out[:CAP]
            if isinstance(node.op, ast.Mod):
                return [re.sub(r'%[-+ #0]*[\d.]*[sdrf]', '*', a) if isinstance(a, str) else UNKNOWN for a in left]
            return [UNKNOWN]
        if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            items = []
            for element in node.elts:
                items.extend(self.values(module, element, env, depth + 1))
            return [ListValue(items[:CAP * 4])]
        if isinstance(node, ast.IfExp):
            return (recurse(node.body) + recurse(node.orelse))[:CAP]
        if isinstance(node, ast.Call):
            return self.call(module, node, env, depth)
        if isinstance(node, ast.Subscript):
            base = recurse(node.value)
            if self.package_paths and isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str):
                entries = [value[node.slice.value] for value in base
                           if isinstance(value, dict) and node.slice.value in value]
                if entries:
                    return entries
            if isinstance(node.value, ast.Attribute) and node.value.attr == 'parents':
                inner = self.values(module, node.value.value, env, depth + 1)
                index = node.slice.value if isinstance(node.slice, ast.Constant) else None
                if isinstance(index, int):
                    out = []
                    for v in inner:
                        if isinstance(v, PathValue):
                            s = segments(v.text)
                            count = len(s) - 1 - index
                            if count > 0:
                                out.append(PathValue('/'.join(s[:count])))
                            elif self.package_paths and s[:1] == ['{package}']:
                                out.append(PathValue('/'.join(['{package}'] + ['..'] * (1 - count))))
                            else:
                                out.append(UNKNOWN)
                    return out or [UNKNOWN]
            if self.dotted(node.value) == 'os.environ' and isinstance(node.slice, ast.Constant) and node.slice.value in self.ENV_ROOTS:
                return [PathValue(self.root(self.ENV_ROOTS[node.slice.value]))]
            return [UNKNOWN]
        return [UNKNOWN]

    ENV_ROOTS = {'FIN516_DATA_DIR': '{data}', 'FIN516_RESULTS_DIR': '{results}', 'FIN516_WORK_DIR': '{work}',
                 'FIN516_PAPER_DIR': '{paper}', 'FIN516_RUN_ROOT': '{run}', 'FIN516_RAW_DIR': '{raw}',
                 'FIN516_RAW_ROOT': '{raw}', 'FIN516_REPO_DIR': '{repo}', 'FIN516_PACKAGE_DIR': '{package}'}
    CONFIG_ATTRS = {'DATA_DIR': '{data}', 'RESULTS_DIR': '{results}', 'WORK_DIR': '{work}', 'PAPER_DIR': '{paper}',
                    'REPO_DIR': '{repo}', 'RAW_DIR': '{raw}', 'PACKAGE_DIR': '{package}'}

    def attribute(self, module, node, env, depth):
        if isinstance(node.value, ast.Name) and node.value.id in ('args', 'arguments') and node.attr in self.cli:
            return [PathValue(self.cli[node.attr])]
        if isinstance(node.value, ast.Name) and node.value.id in ('config', '_fin_config') and node.attr in self.CONFIG_ATTRS:
            return [PathValue(self.root(self.CONFIG_ATTRS[node.attr]))]
        base_values = self.values(module, node.value, env, depth + 1)
        out = []
        for base in base_values:
            if isinstance(base, ModuleValue):
                target = base.info
                if target.relative.endswith('config.py') and node.attr in self.CONFIG_ATTRS:
                    out.append(PathValue(self.root(self.CONFIG_ATTRS[node.attr])))
                elif node.attr in target.env:
                    out.extend(target.env[node.attr])
                else:
                    out.append(UNKNOWN)
            elif isinstance(base, PathValue):
                s = segments(base.text)
                if node.attr == 'parent':
                    if self.package_paths and s and s[0] == '{package}' and all(part == '..' for part in s[1:]):
                        out.append(PathValue(base.text + '/..'))
                    else:
                        out.append(PathValue(base.text.rsplit('/', 1)[0]) if '/' in normalise(base.text) else UNKNOWN)
                elif node.attr == 'name':
                    out.append(s[-1] if s else UNKNOWN)
                elif node.attr == 'stem':
                    out.append(s[-1].rsplit('.', 1)[0] if s else UNKNOWN)
                elif node.attr == 'parents':
                    out.append(UNKNOWN)
                else:
                    out.append(UNKNOWN)
            else:
                out.append(UNKNOWN)
        return out or [UNKNOWN]

    def call(self, module, node, env, depth):
        func = node.func
        args = lambda i: self.values(module, node.args[i], env, depth + 1) if len(node.args) > i else [UNKNOWN]
        name = func.attr if isinstance(func, ast.Attribute) else func.id if isinstance(func, ast.Name) else ''
        chain = self.dotted(func)
        if self.package_paths and chain == 'json.loads' and node.args:
            reader = node.args[0]
            if isinstance(reader, ast.Call) and isinstance(reader.func, ast.Attribute) and reader.func.attr == 'read_text':
                for value in self.values(module, reader.func.value, env, depth + 1):
                    if isinstance(value, PathValue) and value.text.startswith('{package}/'):
                        file = (self.package / value.text.removeprefix('{package}/')).resolve()
                        if file.is_relative_to(self.package) and file.suffix == '.json' and file.is_file():
                            return [json.loads(file.read_text())]
        if chain.endswith('config.resolve') or chain in ('resolve',) and node.args and isinstance(node.args[0], ast.Constant) and node.args[0].value in ROOT_KINDS:
            if node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                kind = node.args[0].value
                suffix = self.values(module, node.args[1], env, depth + 1) if len(node.args) > 1 else ['']
                out = []
                for s in suffix:
                    t = self.text(s)
                    out.append(PathValue(self.root('{' + kind + '}') + ('/' + t if t else '')))
                return out
            return [UNKNOWN]
        if name in ('Path', 'PurePath') and isinstance(func, (ast.Name, ast.Attribute)):
            if not node.args:
                return [PathValue('.')]
            return [PathValue(self.text(a)) if not isinstance(a, PathValue) else a for a in args(0)]
        if chain in ('os.environ.get', 'os.getenv') and node.args and isinstance(node.args[0], ast.Constant):
            key = node.args[0].value
            if key in self.ENV_ROOTS:
                return [PathValue(self.root(self.ENV_ROOTS[key]))]
            return [UNKNOWN]
        if chain == 'os.path.join':
            out = ['']
            for i in range(len(node.args)):
                options = [self.text(v) for v in args(i)]
                out = [(a + '/' + b if a else b) for a in out for b in options][:CAP]
            return [PathValue(o) if o.startswith(('{', '/')) else o for o in out]
        if chain in ('os.path.dirname',):
            return [PathValue(parent_of(v.text) or '.') if isinstance(v, PathValue) else UNKNOWN for v in args(0)]
        if chain in ('str', 'os.fspath', 'os.path.abspath', 'os.path.realpath', 'os.path.expanduser') and node.args:
            return args(0)
        if isinstance(func, ast.Attribute):
            owner = self.values(module, func.value, env, depth + 1)
            out = []
            for base in owner:
                if isinstance(base, PathValue):
                    if name in ('resolve', 'expanduser', 'absolute', 'as_posix', '__fspath__'):
                        out.append(base)
                    elif name in ('joinpath',):
                        t = base.text
                        for i in range(len(node.args)):
                            t += '/' + self.text(args(i)[0])
                        out.append(PathValue(t))
                    elif name == 'with_suffix':
                        s = base.text
                        out.append(PathValue(re.sub(r'\.[^./]*$', '', s) + self.text(args(0)[0])))
                    elif name == 'with_name':
                        out.append(PathValue(parent_of(base.text) + '/' + self.text(args(0)[0])))
                    elif name == 'relative_to':
                        out.append(UNKNOWN)
                    else:
                        out.append(UNKNOWN)
                elif isinstance(base, str):
                    if name == 'format':
                        out.append(re.sub(r'\{[^{}]*\}', '*', base))
                    elif name in ('strip', 'rstrip', 'lstrip', 'lower', 'upper', 'replace'):
                        out.append(base)
                    else:
                        out.append(UNKNOWN)
                else:
                    out.append(UNKNOWN)
            if out and all(o is UNKNOWN or o == UNKNOWN for o in out):
                pass
            if name == 'spec_from_file_location' and len(node.args) > 1:
                return [SpecValue(self.text(v)) for v in args(1)]
            if name == 'module_from_spec' and node.args:
                out = []
                for v in args(0):
                    if isinstance(v, SpecValue):
                        file = self.package_file(v.text)
                        info = self.load(file) if file and file.is_file() else None
                        out.append(ModuleValue(info) if info else UNKNOWN)
                return out or [UNKNOWN]
            if name == 'import_module' and node.args and isinstance(node.args[0], ast.Constant):
                file = self.find_module(module, str(node.args[0].value))
                info = self.load(file) if file else None
                return [ModuleValue(info)] if info else [UNKNOWN]
            return self.user_function(module, node, env, depth) or out or [UNKNOWN]
        if isinstance(func, ast.Name):
            return self.user_function(module, node, env, depth) or [UNKNOWN]
        return [UNKNOWN]

    def dotted(self, node):
        parts = []
        while isinstance(node, ast.Attribute):
            parts.append(node.attr)
            node = node.value
        if isinstance(node, ast.Name):
            parts.append(node.id)
        return '.'.join(reversed(parts))

    def user_function(self, module, node, env, depth):
        """Value returned by a local helper (variant_root, eventpath, refpred, ...), with call arguments bound."""
        func = node.func
        target, owner = None, module
        if isinstance(func, ast.Name):
            if func.id in module.functions:
                target = module.functions[func.id]
            elif func.id in module.env and False:
                pass
            else:
                origin = getattr(module, 'imported', {}).get(func.id)
                if origin and func.id in origin.functions:
                    target, owner = origin.functions[func.id], origin
        elif isinstance(func, ast.Attribute):
            for base in self.values(module, func.value, env, depth + 1):
                if isinstance(base, ModuleValue) and func.attr in base.info.functions:
                    target, owner = base.info.functions[func.attr], base.info
        if target is None or depth > 6:
            return None
        local = {}
        names = [a.arg for a in target.args.args]
        defaults = target.args.defaults
        for i, argname in enumerate(names):
            local[argname] = [UNKNOWN]
            if i >= len(names) - len(defaults):
                local[argname] = self.values(owner, defaults[i - (len(names) - len(defaults))], {}, depth + 1)
        for i, arg in enumerate(node.args):
            if i < len(names):
                local[names[i]] = self.values(module, arg, env, depth + 1)
        for keyword in node.keywords:
            if keyword.arg in local:
                local[keyword.arg] = self.values(module, keyword.value, env, depth + 1)
        for statement in sorted((n for n in ast.walk(target) if isinstance(n, (ast.Assign, ast.Import, ast.ImportFrom))), key=lambda n: (n.lineno, n.col_offset)):
            self.statement(owner, statement, local, depth + 1)
        out = []
        for ret in (n for n in ast.walk(target) if isinstance(n, ast.Return) and n.value is not None):
            out.extend(self.values(owner, ret.value, local, depth + 1))
        return out[:CAP] or None

    # -- statements
    def statement(self, module, node, env, depth):
        if isinstance(node, ast.Assign):
            values = self.values(module, node.value, env, 0 if depth is None else depth)
            for target in node.targets:
                self.assign(target, values, env)
        elif isinstance(node, (ast.For, ast.comprehension)):
            self.loop(module, node.target, node.iter, env)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                file = self.find_module(module, alias.name)
                info = self.load(file) if file else (self.config_stub(alias.name))
                if info:
                    env[(alias.asname or alias.name).split('.')[0]] = [ModuleValue(info)]
        elif isinstance(node, ast.ImportFrom):
            if node.level or not node.module:
                return
            file = self.find_module(module, node.module)
            info = self.load(file) if file else None
            if info is None:
                for alias in node.names:
                    if alias.name in ('config', '_fin_config') and self.config_stub('config'):
                        env[alias.asname or alias.name] = [ModuleValue(self.config_stub('config'))]
                return
            for alias in node.names:
                if alias.name == '*':
                    for key, value in info.env.items():
                        env.setdefault(key, value)
                    module.__dict__.setdefault('imported', {}).update({k: info for k in info.functions})
                    continue
                if alias.name in info.env:
                    env[alias.asname or alias.name] = info.env[alias.name]
                if alias.name in info.functions:
                    module.__dict__.setdefault('imported', {})[alias.asname or alias.name] = info
                else:
                    sub = self.find_module(module, node.module + '.' + alias.name)
                    if sub:
                        sub_info = self.load(sub)
                        if sub_info:
                            env[alias.asname or alias.name] = [ModuleValue(sub_info)]
        elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
            chain = self.dotted(node.value.func)
            if chain in ('sys.path.insert', 'sys.path.append', '_fin_sys.path.insert') and node.value.args:
                argument = node.value.args[-1]
                for value in self.values(module, argument, env, 0):
                    directory = self.package_dir(value.text) if isinstance(value, PathValue) else None
                    if directory and directory not in module.search:
                        module.search.insert(0, directory)

    def iter_values(self, module, node, env, depth=0):
        """Possible items of an iterable expression; None when the items cannot be listed."""
        if depth > 4:
            return None
        if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            items = []
            for element in node.elts:
                items.extend(self.values(module, element, env, 0))
            return items
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            left, right = self.iter_values(module, node.left, env, depth + 1), self.iter_values(module, node.right, env, depth + 1)
            return None if left is None or right is None else left + right
        if isinstance(node, (ast.ListComp, ast.GeneratorExp, ast.SetComp)) and len(node.generators) == 1 and isinstance(node.generators[0].target, ast.Name):
            generator = node.generators[0]
            source = self.iter_values(module, generator.iter, env, depth + 1)
            if source is None:
                return None
            items = []
            for value in source[:CAP]:
                inner = dict(env)
                inner[generator.target.id] = [value]
                items.extend(self.values(module, node.elt, inner, 0))
            return items
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ('sorted', 'list', 'tuple', 'set', 'reversed') and node.args:
            return self.iter_values(module, node.args[0], env, depth + 1)
        if self.package_paths and isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == 'items':
            for value in self.values(module, node.func.value, env, depth + 1):
                if isinstance(value, dict) and len(value) <= CAP:
                    return [ListValue(list(pair)) for pair in value.items()]
        if isinstance(node, (ast.Name, ast.Attribute, ast.Call)):
            lists = [v for v in self.values(module, node, env, depth + 1) if isinstance(v, ListValue)]
            if lists:
                return [item for v in lists for item in v.items]
        return None

    def loop(self, module, target, iterable, env):
        """`for name in [a, b]` binds the name to every listed value; anything else binds an unknown."""
        items = self.iter_values(module, iterable, env)
        if (isinstance(target, ast.Name) or self.package_paths) and items:
            self.assign(target, items[:CAP], env)
        else:
            self.assign(target, [UNKNOWN], env)

    def config_stub(self, name):
        if name in ('config', '_fin_config'):
            return self.load(self.package / 'config.py')
        return None

    def assign(self, target, values, env):
        if isinstance(target, ast.Name):
            current = env.get(target.id, [])
            env[target.id] = (current + [v for v in values if v not in current])[:CAP]
        elif isinstance(target, (ast.Tuple, ast.List)):
            for index, element in enumerate(target.elts):
                matching = [value.items[index] for value in values
                            if self.package_paths and isinstance(value, ListValue) and len(value.items) == len(target.elts)]
                self.assign(element, matching or [UNKNOWN], env)


# ---------------------------------------------------------------- operations found in a script

WRITE_METHODS = ('to_parquet', 'to_csv', 'to_json', 'to_pickle', 'to_feather', 'to_excel', 'to_hdf', 'savefig')
WRITE_FUNCTIONS = {'np.save': 0, 'numpy.save': 0, 'np.savez': 0, 'np.savez_compressed': 0, 'numpy.savez': 0,
                   'numpy.savez_compressed': 0, 'np.savetxt': 0, 'pq.write_table': 1, 'joblib.dump': 1,
                   'torch.save': 1, 'shutil.copy': 1, 'shutil.copy2': 1, 'shutil.copyfile': 1, 'shutil.copytree': 1,
                   'shutil.move': 1, 'os.rename': 1, 'os.replace': 1, 'os.symlink': 1, 'plt.savefig': 0}
READ_FUNCTIONS = {'pd.read_parquet': 0, 'pd.read_csv': 0, 'pd.read_json': 0, 'pd.read_pickle': 0, 'pd.read_feather': 0,
                  'pd.read_excel': 0, 'pd.read_table': 0, 'pandas.read_parquet': 0, 'pandas.read_csv': 0, 'np.load': 0,
                  'numpy.load': 0, 'pq.read_table': 0, 'pq.ParquetFile': 0, 'os.listdir': 0, 'os.path.exists': 0,
                  'os.path.isfile': 0, 'os.path.isdir': 0, 'os.stat': 0, 'joblib.load': 0, 'torch.load': 0,
                  'shutil.copy': 0, 'shutil.copy2': 0, 'shutil.copyfile': 0, 'shutil.copytree': 0, 'shutil.move': 0,
                  'os.rename': 0, 'os.replace': 0}
READ_METHODS = ('read_text', 'read_bytes', 'exists', 'is_file', 'is_dir', 'stat', 'iterdir')
WRITE_MODE = re.compile(r'[wax+]')


def mode_of(call, position):
    for keyword in call.keywords:
        if keyword.arg == 'mode' and isinstance(keyword.value, ast.Constant):
            return str(keyword.value.value)
    if len(call.args) > position and isinstance(call.args[position], ast.Constant):
        return str(call.args[position].value)
    return 'r'


class Examiner:
    """Finds the write, mkdir and read operations of one module, following calls into small helpers."""

    def __init__(self, scanner, module):
        self.scanner, self.module = scanner, module
        self.found, self.seen, self.expanded = [], set(), set()

    def add(self, module, kind, value, line, via):
        if isinstance(value, PathValue) and has_known_root(value.text):
            key = (kind, value.text, module.relative, line)
            if key not in self.seen:
                self.seen.add(key)
                self.found.append(dict(kind=kind, path=value.text, line=line, file=module.relative, via=via))

    def run(self):
        module = self.module
        top = [n for n in ast.walk(module.tree) if not module.inside_function(n)]
        self.visit(module, top, dict(module.env), '', 0)
        for function in module.functions.values():
            unknown = {a.arg: [UNKNOWN] for a in function.args.args if a.arg not in self.scanner.cli}
            self.visit(module, list(ast.walk(function)), {**module.env, **unknown}, '', 0)
        return self.found

    def visit(self, module, nodes, local, via, depth):
        for statement in sorted((n for n in nodes if isinstance(n, (ast.Assign, ast.Import, ast.ImportFrom, ast.For, ast.comprehension))),
                                key=order_key):
            self.scanner.statement(module, statement, local, None)
        for node in nodes:
            if isinstance(node, ast.Call):
                self.call(module, node, local, via, depth)

    def call(self, module, call, local, via, depth):
        scanner = self.scanner
        ev = lambda n: scanner.values(module, n, local, 0)
        func = call.func
        chain = scanner.dotted(func)
        name = func.attr if isinstance(func, ast.Attribute) else func.id if isinstance(func, ast.Name) else ''
        line = call.lineno
        add = lambda kind, value: self.add(module, kind, value, line, via)
        if isinstance(func, ast.Attribute):
            for owner in ev(func.value):
                if not isinstance(owner, PathValue):
                    continue
                if name == 'mkdir':
                    parents = any(k.arg == 'parents' and isinstance(k.value, ast.Constant) and k.value.value for k in call.keywords)
                    add('mkdir_parents' if parents else 'mkdir', owner)
                elif name in ('write_text', 'write_bytes', 'touch', 'symlink_to'):
                    add('write', owner)
                elif name == 'open':
                    add('write' if WRITE_MODE.search(mode_of(call, 0)) else 'read', owner)
                elif name in ('rename', 'replace') and call.args:
                    for target in ev(call.args[0]):
                        add('write', target)
                    add('read', owner)
                elif name in ('glob', 'rglob') and call.args:
                    for pattern in ev(call.args[0]):
                        add('read', PathValue(owner.text + ('/**/' if name == 'rglob' else '/') + scanner.text(pattern)))
                elif name in READ_METHODS:
                    add('read', owner)
            if name in WRITE_METHODS:
                node = call.args[0] if call.args else next((k.value for k in call.keywords if k.arg == 'path_or_buf'), None)
                for target in (ev(node) if node is not None else []):
                    add('write', target)
        for table, kind in ((WRITE_FUNCTIONS, 'write'), (READ_FUNCTIONS, 'read')):
            for key, index in table.items():
                if chain == key or chain.endswith('.' + key):
                    if len(call.args) > index:
                        for target in ev(call.args[index]):
                            add(kind, target)
        if chain in ('open', 'io.open') and call.args:
            for target in ev(call.args[0]):
                add('write' if WRITE_MODE.search(mode_of(call, 1)) else 'read', target)
        if chain in ('os.makedirs', 'os.mkdir') and call.args:
            for target in ev(call.args[0]):
                add('mkdir_parents' if chain == 'os.makedirs' else 'mkdir', target)
        if chain.endswith(('.read_parquet', '.read_csv')) and call.args and not chain.startswith(('pd.', 'pandas.')):
            for target in ev(call.args[0]):
                add('read', target)
        helper = scanner.helper(module, call, local)
        if helper is not None and depth < 3:
            function, owner = helper
            bound = scanner.bind(module, call, local, function)
            key = (owner.relative, function.name, tuple(sorted((k, tuple(map(repr, v))) for k, v in bound.items())))
            if key not in self.expanded:
                self.expanded.add(key)
                inner = dict(owner.env)
                inner.update(bound)
                self.visit(owner, list(ast.walk(function)), inner, f'{function.name} called at {module.relative.split("/")[-1]}:{line}', depth + 1)


def scan_script(scanner, relative):
    """Operations of a script and of the package modules it imports (dicts with kind, path, file, line)."""
    path = scanner.package / relative
    module = scanner.load(path)
    if module is None:
        return []
    result, done = [], set()

    def collect(mod):
        if mod is None or mod.relative in done:
            return
        done.add(mod.relative)
        result.extend(Examiner(scanner, mod).run())
        for value in list(mod.env.values()):
            for item in value:
                if isinstance(item, ModuleValue) and item.info.relative not in done and item.info.relative.startswith(('code/', 'pipeline/')) is not None:
                    collect(item.info)
        for origin in getattr(mod, 'imported', {}).values():
            collect(origin)
    collect(module)
    unique = {}
    for item in result:
        unique.setdefault((item['kind'], item['path'], item['file'], item['line']), item)
    return list(unique.values())


def _helper(self, module, call, local):
    func = call.func
    if isinstance(func, ast.Name):
        if func.id in module.functions:
            return module.functions[func.id], module
        origin = getattr(module, 'imported', {}).get(func.id)
        if origin and func.id in origin.functions:
            return origin.functions[func.id], origin
    elif isinstance(func, ast.Attribute):
        for base in self.values(module, func.value, local, 0):
            if isinstance(base, ModuleValue) and func.attr in base.info.functions:
                return base.info.functions[func.attr], base.info
    return None


def _bind(self, module, call, local, function):
    names = [a.arg for a in function.args.args]
    bound = {n: [UNKNOWN] for n in names}
    for i, arg in enumerate(call.args):
        if i < len(names):
            bound[names[i]] = self.values(module, arg, local, 0)
    for keyword in call.keywords:
        if keyword.arg in bound:
            bound[keyword.arg] = self.values(module, keyword.value, local, 0)
    return bound


Scanner.helper = _helper
Scanner.bind = _bind


# ---------------------------------------------------------------- the plan and the check

def rooted_pattern(value):
    """Symbolic path of a stages.json entry such as 'data:derived/x', 'results/x', 'work:logs' or 'render/paper'."""
    if ':' in value:
        kind, relative = value.split(':', 1)
        return normalise('{' + kind + '}/' + relative)
    return normalise('{run}/' + value)


def plan_tasks(package=P, months=None, stages=None, graph_text=None):
    """The real task graph (same builders as the launcher), without any scheduler call."""
    import sys
    pipeline = str(Path(package) / 'pipeline')
    if pipeline not in sys.path:
        sys.path.insert(0, pipeline)
    if str(package) not in sys.path:
        sys.path.insert(0, str(package))
    import adapters
    graph = json.loads(graph_text if graph_text is not None else (Path(package) / 'pipeline/stages.json').read_text())
    months = months or [f'{y}-{m:02d}' for y in range(2020, 2027) for m in range(1, 13) if (y, m) <= (2026, 11)]
    plan = []
    for name in graph['stage_order']:
        if stages and name not in stages:
            continue
        spec = graph['stages'][name]
        tasks = ([dict(id='0', internal=name, commands=[])] if name in ('init', 'environment') else adapters.records(name, months, False))
        for index, task in enumerate(tasks):
            task = dict(task, stage=name, parents=spec.get('parents', []), prerequisites=spec['depends'], position=index)
            plan.append(task)
    return graph, plan


def stage_closure(graph):
    closure = {}
    for name in graph['stage_order']:
        seen = set()
        stack = list(graph['stages'][name].get('depends', []))
        while stack:
            dep = stack.pop()
            if dep not in seen:
                seen.add(dep)
                stack.extend(graph['stages'][dep].get('depends', []))
        closure[name] = seen
    return closure


def launcher_directories(task):
    """Directories that exist when the task starts because the launcher or the wrapper made them."""
    dirs = list(BASE_DIRECTORIES)
    if task['stage'] in SKIP_PARENT_STAGES:
        return dirs
    for parent in task.get('parents', []):
        path = rooted_pattern(parent)
        directory = parent_of(path) if '.' in segments(path)[-1] else path
        dirs.append(directory)
        if task['stage'] in LAUNCHER_STAGES:
            base = parent_of(directory) if segments(directory)[-1] in ('tables', 'parts') else directory
            dirs.extend(base + '/' + child for child in CHILD_DIRECTORIES)
    return dirs


def strict_match(needed, created):
    """A segment the code computes (`*` in the creator) never proves that a specifically named directory exists."""
    if needed == created:
        return True
    if created == UNKNOWN:
        return needed == UNKNOWN or '*' in needed
    if '*' in created:
        return '*' in needed or bool(re.fullmatch(re.escape(created).replace(r'\*', '.*'), needed))
    if '*' in needed:
        return bool(re.fullmatch(re.escape(needed).replace(r'\*', '.*'), created))
    return False


def covered(directory, available):
    """True when `directory` exists given the available directories (equal, or an ancestor of one)."""
    need = segments(directory)
    for entry in available:
        have = segments(entry)
        if len(have) >= len(need) and all(strict_match(n, h) for n, h in zip(need, have)):
            return True
    return False


# Commands pipeline/task.py builds itself for the stages without a task list (see task.assets) and the modes of
# code/04_trading/run_stage.py; each entry: (script, command-line options as symbolic paths).
PAPER_BUILD_ROOTS = {'{paper}': '{run}/render/paper', '{work}': '{run}/render/runtime'}  # build_new_results.py sets these for its children
RENDER_CLI = {'results': '{results}', 'output': '{run}/render', 'protocol': '{package}/pipeline/protocol.json'}
INTERNAL_COMMANDS = {
    'claims': [('pipeline/claim_checks.py', {'results': '{results}', 'output': '{results}/claim_checks.json'}, {})],
    'L': [('recompute_ledger.py', {'results': '{results}', 'out': '{results}/ledger', 'paper': '{run}/manuscript_source',
                                   'specs': '{package}/ledger_specs.json', 'protocol': '{package}/pipeline/protocol.json'}, {})],
    'A': [('code/06_paper_assets/build_new_results.py', RENDER_CLI, {}),
          ('recompute_ledger.py', {'results': '{results}', 'out': '{run}/render/paper/ledger', 'paper': '{run}/render/paper',
                                   'specs': '{package}/ledger_specs.json', 'protocol': '{package}/pipeline/protocol.json'}, {})],
    'comparison': [('compare_results.py', {'reference': '{package}/stored_results', 'new': '{results}', 'out': '{work}/comparison'}, {}),
                   ('compare_paper_build.py', {}, {}),
                   ('code/06_paper_assets/paper_precision.py', {'reference-paper': '{package}/paper', 'new-paper': '{run}/render/paper',
                                                                'pdf-comparison': '{work}/pdf_comparison/comparison.json',
                                                                'comparison-dir': '{work}/comparison'}, {})],
}
DISPATCHED_MODES = {('code/04_trading/run_stage.py', 'cumret'): ['code/04_trading/cumret/compute.py']}
PAPER_BUILD_SCRIPTS = 'code/06_paper_assets'  # rebuild.py runs these as separate processes (stage A)
WRAPPER_INITIALISED = ('Q1', 'Q2', 'MD')  # pipeline/task.py runs code/05_sensitivity/tasks.py:initialize before these stages


def dispatched_scripts(package, script, cache={}):
    """Package scripts a dispatcher names by string (the dispatcher runs them as separate commands)."""
    key = (str(package), script)
    if key in cache:
        return cache[key]
    found = []
    path = Path(package) / script
    try:
        tree = ast.parse(path.read_text())
    except (OSError, SyntaxError):
        cache[key] = found
        return found
    code = Path(package) / 'code'
    index = {}
    for file in code.rglob('*.py'):
        index.setdefault(file.name, []).append(file)
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value.endswith('.py') and '\n' not in node.value:
            tail = Path(node.value).parts
            for file in index.get(Path(node.value).name, []):
                if tuple(file.parts[-len(tail):]) == tail and str(file.relative_to(package)) != script:
                    found.append(str(file.relative_to(package)))
    cache[key] = sorted(set(found))
    return cache[key]


def script_key(script, cli=None, roots=None):
    """A script together with the options and root replacements it runs with, as one hashable key."""
    if not cli and not roots:
        return script
    return script + '\x00' + json.dumps([cli or {}, roots or {}], sort_keys=True)


def split_key(key):
    if '\x00' not in key:
        return key, {}, {}
    script, rest = key.split('\x00', 1)
    cli, roots = json.loads(rest)
    return script, cli, roots


def analyse(package=P, run_root=None, stages=None, declared_only=False, expand=False, report=None, graph_text=None,
            package_paths=False):
    """Per-task findings: dict(stage, task, kind, ...). Errors are undeclared writes."""
    scanner = Scanner(package, package_paths=package_paths)
    graph, plan = plan_tasks(package, stages=stages, graph_text=graph_text)
    closure = stage_closure(graph)
    cache = {}
    report = set(report) if report else None  # stages whose writes are checked; every stage still counts as a creator

    def script_ops(key):
        if key not in cache:
            script, cli, roots = split_key(key)
            tool = Scanner(package, cli, roots, package_paths=package_paths) if (cli or roots) else scanner
            cache[key] = scan_script(tool, script) if (Path(scanner.package) / split_key(key)[0]).is_file() else []
        return cache[key]

    dispatchers = set(json.loads((Path(package) / 'pipeline/numerical_scopes.json').read_text())['dispatchers'])

    def scripts_of(task):
        named = list(dict.fromkeys(c[0] for c in task.get('commands', []) if c and str(c[0]).endswith('.py')))
        for command in task.get('commands', []):
            named.extend(DISPATCHED_MODES.get((command[0], command[1] if len(command) > 1 else None), []))
        if task['stage'] in INTERNAL_COMMANDS:
            named.extend(script_key(script, cli, roots) for script, cli, roots in INTERNAL_COMMANDS[task['stage']])
        if task['stage'] == 'A':
            named.extend(script_key(str(p.relative_to(package)), RENDER_CLI, PAPER_BUILD_ROOTS)
                         for p in sorted((Path(package) / PAPER_BUILD_SCRIPTS / 'figures').glob('*.py')))
        for script in list(named):
            if expand and script in dispatchers:
                named.extend(dispatched_scripts(Path(package), script))
        return tuple(dict.fromkeys(named))

    def created_by(task, scripts):
        made = []
        for script in scripts:
            for op in script_ops(script):
                if op['kind'] in ('mkdir', 'mkdir_parents'):
                    made.append(op['path'])
                elif op['kind'] == 'write':
                    made.append(parent_of(op['path']))
        for out in task.get('outputs', []) or []:
            path = rooted_pattern(out)
            made.append(parent_of(path) if '.' in segments(path)[-1] else path)
        return made

    stage_made, stage_order, cumulative = {}, {}, {}
    for task in plan:
        name = task['stage']
        stage_made.setdefault(name, set()).update(created_by(task, scripts_of(task)))
        bucket = cumulative.setdefault(name, set())
        task['_before'] = frozenset(bucket)
        bucket.update(created_by(task, scripts_of(task)))
    hook_dirs = [op['path'] for op in script_ops('code/05_sensitivity/tasks.py') if op['kind'] in ('mkdir', 'mkdir_parents')]
    findings, done = [], set()
    for task in plan:
        if report is not None and task['stage'] not in report:
            continue
        scripts = scripts_of(task)
        memo = (task['stage'], scripts, len(task['_before']), tuple(sorted(task.get('parents', []))))
        if memo in done:
            continue
        done.add(memo)
        launcher = launcher_directories(task) + (hook_dirs if task['stage'] in WRAPPER_INITIALISED else [])
        own = [] if declared_only else [op['path'] for s in scripts for op in script_ops(s) if op['kind'] in ('mkdir', 'mkdir_parents')]
        earlier = set(task['_before'])
        for dep in closure[task['stage']]:
            earlier |= stage_made.get(dep, set())
        seen = set()
        for script in scripts:
            for op in script_ops(script):
                if op['kind'] != 'write':
                    continue
                directory = parent_of(op['path'])
                if not directory or segments(op['path'])[1:2] == [UNKNOWN] or (directory, op['file'], op['line']) in seen:
                    continue
                seen.add((directory, op['file'], op['line']))
                if covered(directory, launcher):
                    how = 'declared'
                elif covered(directory, own):
                    how = 'script mkdir'
                elif covered(directory, earlier):
                    how = 'earlier task'
                else:
                    how = 'UNDECLARED'
                findings.append(dict(stage=task['stage'], task=task['id'], position=task['position'], directory=directory, how=how,
                                     file=op['file'], line=op['line'], path=op['path'], script=script.split('\x00')[0]))
    for task in plan:
        task.pop('_before', None)
    return dict(plan=plan, findings=findings, scanner=scanner, graph=graph, script_ops=cache, scripts_of=scripts_of)


def concrete(pattern, run_root):
    """Filesystem pattern of a symbolic path in a given run root (None when it has no place in the run)."""
    run_root = Path(run_root)
    mapping = {'data': run_root / 'data', 'results': run_root / 'results', 'paper': run_root / 'paper',
               'work': run_root / 'work', 'run': run_root, 'repo': run_root / 'work/research_layout',
               'code': run_root / 'work/research_layout/code', 'legacy': run_root / 'work/research_layout/legacy'}
    text = normalise(pattern)
    for kind, base in mapping.items():
        if text == '{' + kind + '}' or text.startswith('{' + kind + '}/'):
            return str(base) + text[len(kind) + 2:]
    return None


def reads_report(result, run_root=None, stages=None):
    """Reads that nothing in the plan writes, declares or leaves in the run: [dict(stage, file, line, path, how)].

    `how` is 'plan' (a task of this or of an earlier stage writes at or below the path), 'declared' (the path
    lies below a declared parent of this or an earlier stage), 'run' (the path exists in the run root) or
    'MISSING'. Only the last one needs a look; the report never fails a launch.
    """
    import glob
    graph, plan, cache = result['graph'], result['plan'], result['script_ops']
    closure = stage_closure(graph)
    writes_of, declared_of, scripts_of = {}, {}, {}
    for task in plan:
        stage = task['stage']
        scripts = set(result['scripts_of'](task))
        for script in scripts:
            if script not in cache:
                cache[script] = []
        scripts_of.setdefault(stage, set()).update(scripts)
        for script in scripts:
            for op in cache.get(script, []):
                if op['kind'] == 'write':
                    writes_of.setdefault(stage, set()).add(op['path'])
        declared_of.setdefault(stage, set()).update(rooted_pattern(p) for p in task.get('parents', []))
        for out in task.get('outputs', []) or []:
            writes_of.setdefault(stage, set()).add(rooted_pattern(out))
    report, seen = [], set()
    for stage in graph['stage_order']:
        if (stages and stage not in stages) or stage not in scripts_of:
            continue
        writes = set(writes_of.get(stage, set()))
        declared = set(declared_of.get(stage, set()))
        for dep in closure[stage]:
            writes |= writes_of.get(dep, set())
            declared |= declared_of.get(dep, set())
        write_segments = [segments(w) for w in writes]
        for script in sorted(scripts_of[stage]):
            for op in cache.get(script, []):
                if op['kind'] != 'read':
                    continue
                path = op['path']
                key = (stage, path, op['file'], op['line'])
                head = segments(path)[0]
                if key in seen or head in ('{raw}', '{user}', '{package}', '{code}', '{legacy}'):
                    continue
                seen.add(key)
                need = segments(path)
                if any(len(w) >= len(need) and all(seg_match(a, b) for a, b in zip(need, w)) for w in write_segments):
                    how = 'plan'
                elif any(is_within(path, d) for d in declared):
                    how = 'declared'
                else:
                    how = 'MISSING'
                if how != 'plan' and run_root:
                    real = concrete(path, run_root)
                    if real and glob.glob(real, recursive=True):
                        how = 'run'
                report.append(dict(stage=stage, file=op['file'], line=op['line'], path=path, how=how, script=script.split('\x00')[0]))
    return report


_MEMO = {}


def analyse_once(package=P, report=None):
    """analyse() once per process and (package, stages.json, stage set): a launcher test suite starts the launcher many times."""
    stages_file = Path(package) / 'pipeline/stages.json'
    stat = stages_file.stat()
    key = (str(package), stat.st_mtime_ns, stat.st_size, tuple(sorted(report or ())))
    if key not in _MEMO:
        _MEMO[key] = analyse(package, report=report)
    return _MEMO[key]


def undeclared(result):
    """Distinct (stage, directory, file, line) writes no declaration or earlier task covers."""
    seen, out = set(), []
    for f in result['findings']:
        if f['how'] == 'UNDECLARED' and (f['stage'], f['directory'], f['file'], f['line']) not in seen:
            seen.add((f['stage'], f['directory'], f['file'], f['line']))
            out.append(f)
    return out


def refusal_message(items):
    lines = ['Undeclared output directories: a task writes into a directory that no stage declares or creates.']
    for f in items:
        lines.append(f"  stage {f['stage']}: {f['file']}:{f['line']} writes {f['path']} (directory {f['directory']}); "
                     'add the directory to the stage parents in pipeline/stages.json')
    return '\n'.join(lines)


# Files of the private original that a script hashes only when they exist; the script records the absent ones itself.
OPTIONAL_CODE_READS = {'code/zero_share/run.sbatch': 'code/05_sensitivity/zero_share/count.py lists it under sources_not_in_package'}


def missing_code_reads(result, package=P):
    """Errors for scripts that read a file below code/ or legacy/ that the package does not ship (source_map.json).

    The layout of a run links exactly the files of source_map.json, so a script that hashes or reads another
    file of the private original (a Slurm script, a helper) stops at the end of its task, for example zero_share/count.py reading code/zero_share/run.sbatch after the whole count was done.
    """
    mapped = {k for k in json.loads((Path(package) / 'source_map.json').read_text()) if k.startswith(('code/', 'legacy/'))}
    problems, seen = [], set()
    for ops in result['script_ops'].values():
        for op in ops:
            path = op['path']
            if op['kind'] != 'read' or not path.startswith(('{code}/', '{legacy}/')) or '*' in path or '.py/' in path:
                continue
            relative = path.replace('{code}/', 'code/', 1).replace('{legacy}/', 'legacy/', 1)
            if relative in mapped or relative in OPTIONAL_CODE_READS or any(k.startswith(relative.rstrip('/') + '/') for k in mapped):
                continue
            if (relative, op['file'], op['line']) not in seen:
                seen.add((relative, op['file'], op['line']))
                problems.append(f"{op['file']}:{op['line']} reads {relative}, which source_map.json does not ship; the run layout has no such file")
    return problems


def static_checks(package=P):
    """Errors for the static gate: undeclared writes, and the places where this module mirrors pipeline/task.py."""
    package = Path(package)
    errors = []
    result = analyse(package)
    errors.extend(f"Undeclared write: stage {f['stage']} {f['file']}:{f['line']} writes below {f['directory']}; add it to the stage parents"
                  for f in undeclared(result))
    task_text = (package / 'pipeline/task.py').read_text()
    wrapper = re.search(r"if stage in \[([^\]]*)\]:\s*\n\s*sys\.path\.insert\(0,str\(P/'code/05_sensitivity'\)\)", task_text)
    if not wrapper or tuple(re.findall(r"'(\w+)'", wrapper.group(1))) != WRAPPER_INITIALISED:
        errors.append('path_preflight.WRAPPER_INITIALISED does not match the stages for which pipeline/task.py runs tasks.initialize')
    children = re.search(r"for child in \[([^\]]*)\]:\s*\n\s*\(base/child\)\.mkdir", task_text)
    if not children or tuple(re.findall(r"'(\w+)'", children.group(1))) != CHILD_DIRECTORIES:
        errors.append('path_preflight.CHILD_DIRECTORIES does not match the child directories pipeline/task.py creates for S1 and S2')
    skipped = re.search(r"if stage not in \[([^\]]*)\]:\s*\n\s*\(path\.parent if path\.suffix", task_text)
    if not skipped or tuple(re.findall(r"'(\w+)'", skipped.group(1))) != SKIP_PARENT_STAGES:
        errors.append('path_preflight.SKIP_PARENT_STAGES does not match the stages for which pipeline/task.py skips creating parents')
    for stage, needle in (('claims', 'pipeline/claim_checks.py'), ('L', 'recompute_ledger.py'), ('A', 'rebuild.py'),
                          ('comparison', 'compare_results.py'), ('comparison', 'compare_paper_build.py'),
                          ('comparison', 'paper_precision.py')):
        if needle not in task_text:
            errors.append(f'pipeline/task.py no longer runs {needle} for stage {stage}; update path_preflight.INTERNAL_COMMANDS')
    if 'build_new_results.py' not in (package / 'rebuild.py').read_text():
        errors.append('rebuild.py no longer builds through code/06_paper_assets/build_new_results.py; update path_preflight.INTERNAL_COMMANDS')
    for stage in ('claims', 'L', 'A', 'comparison'):
        for script, _, _ in INTERNAL_COMMANDS[stage]:
            if not (package / script).is_file():
                errors.append(f'path_preflight.INTERNAL_COMMANDS names a missing script: {script}')
    errors.extend(missing_code_reads(result, package))
    closure = stage_closure(result['graph'])
    for entry in json.loads((package / 'pipeline/ledger_inputs.json').read_text())['inputs']:
        if entry['stage'] not in closure['L']:
            errors.append(f"Ledger input {entry['source']} is produced by stage {entry['stage']}, which stage L does not wait for")
    return errors


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--stages', default='')
    ap.add_argument('--declared-only', action='store_true')
    ap.add_argument('--json')
    ap.add_argument('--all', action='store_true', help='list every write, not only the undeclared ones')
    args = ap.parse_args(argv)
    result = analyse(stages=set(filter(None, args.stages.split(','))) or None, declared_only=args.declared_only)
    items = undeclared(result)
    if args.json:
        Path(args.json).write_text(json.dumps(result['findings'] if args.all else items, indent=1))
    print(refusal_message(items) if items else 'path preflight: every written directory is declared or created')
    return 1 if items else 0


if __name__ == '__main__':
    raise SystemExit(main())
