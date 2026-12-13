"""Find exact (==, !=, array_equal ...) numerical self-checks in shipped code.

A finding is a comparison that is likely to be applied to computed floating-point values:
  * `==` / `!=` where an operand is a float literal, a call to abs/max/min/sum/float/np.max/np.abs/...
    or a name that reads like an error, difference, deviation or residual;
  * np.array_equal, np.testing.assert_array_equal / assert_equal, pandas assert_frame_equal /
    assert_series_equal with exact settings, DataFrame/Series .equals, and (a == b).all() / np.all(a == b)
    over arrays whose operand names look numerical.
The scan is deliberately broad; tests/catalogue_and_exact_equality/exact_equality_audit.json records the decision for each
reviewed statement, and the static test fails on any statement that is not recorded.
"""
import ast
import re
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[2]
SKIP_PARTS = {'tests', '__pycache__', 'wheelhouse', 'stored_results'}
REFERENCEISH = re.compile(r'(_new|_old|reference|_ref\b|\bref\b|expected|saved|baseline|_source|_copy|recomputed|archived|existing|stored|original|_actual|\bpred|\bpv\b)', re.I)
NOT_NUMERIC = re.compile(r'(len\(|tolist|event_id|sha|hexdigest|\.index|returncode|set\(|\.columns|\.month|\.day|\.model|\.period|\.horizon|\.sample|\.role|\.scale|\.driver|\.variant|\.feature_set|\.version|\.protocol|\.theta|\.year|\.h\b|\.L\b|_ast|_merge|\bPATH\b|\bPath\b|RESULTS_DIR|returncode)')
ERRORISH = re.compile(r'(^|_)(err|errs|error|errors|diff|diffs|delta|resid|residual|residuals|gap|dev|devs|drift|mismatch|abserr|maxerr|max_err|max_abs|maxabs|disagree)(_|$)', re.I)
FLOAT_CALLS = {'abs', 'max', 'min', 'sum', 'float', 'nanmax', 'nanmin', 'nansum', 'mean', 'median', 'std', 'var', 'amax', 'amin', 'fabs', 'norm', 'cumsum', 'dot', 'prod'}
EXACT_ARRAY_CALLS = {'array_equal', 'assert_array_equal', 'assert_equal', 'assert_frame_equal', 'assert_series_equal', 'assert_array_almost_equal_nulp', 'equals', 'array_equiv'}


def _name(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Subscript):
        key = node.slice
        if isinstance(key, ast.Constant) and isinstance(key.value, str):
            return key.value
        return _name(node.value)
    return ''


def _operand_reason(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, float):
        return 'float literal'
    if isinstance(node, ast.UnaryOp):
        return _operand_reason(node.operand)
    if isinstance(node, ast.Call):
        func = _name(node.func)
        if func in FLOAT_CALLS:
            return f'call {func}()'
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Sub):
        return 'difference'
    name = _name(node)
    if name and ERRORISH.search(name):
        return f'name {name}'
    return ''


def scan_source(text, relative='<memory>'):
    """[(relative path, line, kind, statement text)] for the findings of one source file."""
    tree = ast.parse(text)
    lines = text.splitlines()
    findings = []

    def statement(node):
        return ' '.join(lines[node.lineno-1].split())

    for node in ast.walk(tree):
        if isinstance(node, ast.Compare) and any(isinstance(op, (ast.Eq, ast.NotEq)) for op in node.ops):
            operands = [node.left, *node.comparators]
            reason = next((r for r in map(_operand_reason, operands) if r), '')
            if not reason:
                segments = [ast.get_source_segment(text, o) or '' for o in operands]
                plain = not any(isinstance(o, ast.Constant) for o in operands)
                if plain and any(REFERENCEISH.search(x) for x in segments) and not any(NOT_NUMERIC.search(x) for x in segments):
                    reason = 'reference operand'
            if reason:
                findings.append((relative, node.lineno, 'compare:' + reason, statement(node)))
        elif isinstance(node, ast.Call) and _name(node.func) in EXACT_ARRAY_CALLS:
            findings.append((relative, node.lineno, 'call:' + _name(node.func), statement(node)))
    return findings


def shipped_files(package=PACKAGE):
    for path in sorted(package.rglob('*.py')):
        parts = set(path.relative_to(package).parts)
        if parts & SKIP_PARTS:
            continue
        yield path


def scan(package=PACKAGE):
    found = []
    for path in shipped_files(package):
        try:
            found += scan_source(path.read_text(), str(path.relative_to(package)))
        except SyntaxError:
            found.append((str(path.relative_to(package)), 0, 'syntax', 'unparseable'))
    return found


if __name__ == '__main__':
    import sys
    for row in scan():
        print('%s:%d\t%s\t%s' % row)
