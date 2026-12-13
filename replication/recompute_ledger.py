"""Compute the paper register from result tables and a versioned protocol.

No delivered ledger, macro, or reference table is opened by this module.
An output directory is published by one rename only after every key succeeds.
"""
from pathlib import Path
import argparse
import csv
from decimal import Decimal, InvalidOperation
import hashlib
import json
import math
import os
import re
import shutil
import tempfile

PACKAGE = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def number(value):
    try:
        result = Decimal(str(value))
    except InvalidOperation as exc:
        raise ValueError(f"Expected a number, got {value!r}") from exc
    if not result.is_finite():
        raise ValueError(f"Nonfinite number: {value!r}")
    return result


def equal(a, b):
    if str(a) == str(b):
        return True
    try:
        return number(a) == number(b)
    except ValueError:
        return False


def matches(row, filters):
    for key, rule in filters.items():
        value = row[key]
        if not isinstance(rule, dict):
            if not equal(value, rule):
                return False
            continue
        for op, want in rule.items():
            if op == 'in': ok = any(equal(value, x) for x in want)
            elif op == 'ne': ok = not equal(value, want)
            elif op == 'prefix': ok = value.startswith(want)
            elif op == 'finite':
                try: number(value); ok = True
                except ValueError: ok = False
                ok = ok == want
            elif op in ('gt', 'ge', 'lt', 'le'):
                try:
                    a, b = number(value), number(want)
                    ok = {'gt': a > b, 'ge': a >= b, 'lt': a < b, 'le': a <= b}[op]
                except ValueError: ok = False
            else: raise ValueError(f"Unknown filter operator {op}")
            if not ok: return False
    return True


class Computer:
    def __init__(self, results, specs, protocol):
        self.root = Path(results).resolve()
        self.specs = {s['id']: s for s in specs}
        if len(self.specs) != len(specs):
            raise ValueError('Duplicate ledger IDs')
        self.protocol = Path(protocol).resolve()
        self.protocol_values = json.loads(self.protocol.read_text())
        self.cache, self.done, self.active, self.sources = {}, {}, set(), {}

    def path(self, rel):
        path = (self.root / rel).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError(f'Source escapes results root: {rel}')
        if not path.is_file(): raise FileNotFoundError(path)
        self.sources[rel] = digest(path)
        return path

    def rows(self, expr):
        rel = expr['source']
        parser=expr.get('numeric_parser','decimal')
        cache_key=(rel,parser)
        if cache_key not in self.cache:
            if parser=='pandas_default_binary64':
                # Explicit compatibility with historical pandas.read_csv extraction;
                # the raw source bytes and this parser choice remain in the audit.
                import pandas as pd
                self.cache[cache_key]=[{k:str(v) for k,v in row.items()} for row in pd.read_csv(self.path(rel)).to_dict('records')]
            elif parser=='decimal':
                with self.path(rel).open(newline='', encoding='utf-8-sig') as stream:
                    self.cache[cache_key] = list(csv.DictReader(stream))
            else:raise ValueError(f'Unknown numeric parser: {parser}')
        hits = [r for r in self.cache[cache_key] if matches(r, expr.get('filters', {}))
                and (not expr.get('any_filters') or any(matches(r, f) for f in expr['any_filters']))]
        if not hits and expr.get('op') != 'count': raise ValueError(f'Empty selection: {expr}')
        return hits

    def evaluate(self, expr):
        if 'ref' in expr:
            return self.compute(expr['ref'])[expr.get('field', 'value')]
        if 'literal' in expr:
            return number(expr['literal'])
        op = expr.get('op', 'cell')
        if op == 'protocol_constant':
            value = self.protocol_values
            for key in expr['key'].split('.'): value = value[key]
            return number(value)
        if op == 'json':
            value = json.loads(self.path(expr['source']).read_text())
            for key in expr['key'].split('.'): value = value[key]
            return number(value)
        if 'args' in expr:
            vals = [self.evaluate(a) for a in expr['args']]
            if op == 'sub':
                if expr.get('arithmetic')=='binary64':return Decimal(repr(float(vals[0])-float(vals[1])))
                return vals[0] - vals[1]
            if op == 'neg': return -vals[0]
            if op == 'abs': return abs(vals[0])
            if op == 'div':
                if vals[1] == 0: raise ZeroDivisionError('Zero ledger denominator')
                return vals[0] / vals[1]
            if op == 'mul': return math.prod(vals)
            if op == 'sum': return sum(vals, Decimal(0))
            if op == 'min': return min(vals)
            if op == 'max': return max(vals)
            if op == 'count': return Decimal(len(vals))
            if op == 'gt': return Decimal(vals[0] > vals[1])
            if op == 'lt': return Decimal(vals[0] < vals[1])
            if op == 'or': return Decimal(any(vals))
            raise ValueError(f'Unknown expression operator {op}')
        rows = self.rows(expr)
        if op == 'count': return Decimal(len(rows))
        if op == 'distinct': return Decimal(len({r[expr['column']] for r in rows}))
        if op == 'paired_gt':
            key, col = expr['pair_key'], expr['column']
            left = [r for r in rows if matches(r, expr['left'])]
            right = [r for r in rows if matches(r, expr['right'])]
            a, b = {r[key]: r[col] for r in left}, {r[key]: r[col] for r in right}
            if len(a) != len(left) or len(b) != len(right) or a.keys() != b.keys():
                raise ValueError('Unpaired or duplicate paired-comparison rows')
            return Decimal(sum(number(a[k]) > number(b[k]) for k in a))
        if 'argmax' in expr:
            xs = [number(r[expr['argmax']]) for r in rows]
            if xs.count(max(xs)) != 1: raise ValueError('Nonunique argmax')
            rows = [rows[xs.index(max(xs))]]
        if op == 'cell':
            if len(rows) != 1: raise ValueError(f"Selector hits {len(rows)} rows: {expr}")
            return rows[0][expr['column']] if expr.get('dtype') == 'string' else number(rows[0][expr['column']])
        xs = [number(r[expr['column']]) for r in rows]
        if op == 'sum': return sum(xs, Decimal(0))
        if op == 'mean': return sum(xs, Decimal(0)) / len(xs)
        if op == 'min': return min(xs)
        if op == 'max': return max(xs)
        if op == 'max_abs': return max(abs(v) for v in xs)
        raise ValueError(f'Unknown table reducer {op}')

    def compute(self, rid):
        if rid in self.done: return self.done[rid]
        if rid in self.active: raise ValueError(f'Cyclic ledger dependency: {rid}')
        self.active.add(rid)
        spec = self.specs[rid]
        try:
            value = self.evaluate(spec['expression'])
            ci = [self.evaluate(x) for x in spec.get('ci', [])]
            if len(ci) not in (0, 2): raise ValueError('Incomplete CI')
            if ci and ci[0] > ci[1]: raise ValueError('Reversed CI')
            result = dict(value=value, ci_lo=ci[0] if ci else '', ci_hi=ci[1] if ci else '')
            self.done[rid] = result
            return result
        except Exception as exc:
            raise ValueError(f'{rid}: {exc}') from exc
        finally:
            self.active.remove(rid)


def format_value(value, rule):
    if rule.get('style') == 'p48':
        import sys
        sys.path.insert(0, str(PACKAGE / 'code/06_paper_assets'))
        from ledger_format import f
        return f(value, rule['id'], rule['unit'])
    if rule.get('kind') == 'str':
        return str(value).replace('_', r'\_')
    # Formatting uses the original binary formatter, after decimal extraction.
    x = float(value) * rule.get('factor', 1)
    nd = rule.get('digits', 3)
    s = format(abs(x) if rule.get('minus') == 'ensure' else x,
               (',' if rule.get('group') else '') + '.' + str(nd) + rule.get('kind', 'f'))
    if rule.get('braced_group'): s = s.replace(',', '{,}')
    if rule.get('minus') == 'ensure' and x < 0 and float(s.replace('{,}', '').replace(',', '')) != 0:
        s = r'\ensuremath{-}' + s
    elif rule.get('minus') == 'math': s = s.replace('-', '$-$')
    return s + rule.get('suffix', '')


def used_keys(paper):
    paper=Path(paper)
    paths=[paper/'main.tex',*(paper/'sections').glob('*.tex'),*(paper/'tables').glob('*.tex')]
    text='\n'.join(re.sub(r'(?<!\\)%[^\n]*','',path.read_text()) for path in paths if path.is_file())
    wrappers=set(re.findall(r'\\(?:newcommand|providecommand|renewcommand)\{\\(\w+)\}\[1\][^\n]*?\\num(?:ci)?\{#1\}',text))
    commands='num(?:ci)?'+''.join('|'+re.escape(w) for w in sorted(wrappers))
    return {key for key in re.findall(r'\\(?:'+commands+r')\{([^}]+)\}',text) if '#' not in key}


def recompute(results, specs_path, out, protocol, paper=None):
    document = json.loads(Path(specs_path).read_text())
    if document['schema_version'] != 1: raise ValueError('Unsupported ledger schema')
    specs = document['entries']
    computer = Computer(results, specs, protocol)
    missing = used_keys(paper) - computer.specs.keys() if paper else set()
    if missing: raise ValueError(f'Missing used keys: {sorted(missing)}')
    for spec in specs: computer.compute(spec['id'])
    out = Path(out).resolve()
    if out.exists(): raise FileExistsError(f'Refusing to replace existing output: {out}')
    out.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix='.' + out.name + '-', dir=out.parent))
    try:
        records, audit = [], []
        for spec in specs:
            rid = spec['id']; values = computer.done[rid]
            records.append(dict(id=rid, **{k: str(v) for k, v in values.items()}, unit=spec['unit'],
                                status='current', fmt=json.dumps(spec['format'], sort_keys=True),
                                macro=format_value(values['value'], spec['format']),
                                source_path=spec.get('source', ''), source_cell=json.dumps(spec['expression'], sort_keys=True)))
            audit.append(dict(id=rid, specification=spec, **{k: str(v) for k, v in values.items()},
                              computation_sha256=hashlib.sha256(json.dumps(dict(spec=spec, values={k: str(v) for k, v in values.items()}, sources=computer.sources, protocol=digest(protocol)), sort_keys=True).encode()).hexdigest()))
        with (temporary / 'ledger.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0])); writer.writeheader(); writer.writerows(records)
        for name, layout in document['macro_files'].items():
            lines = []
            for item in layout:
                if isinstance(item, str): lines.append(item); continue
                spec = computer.specs[item['id']]; values = computer.done[item['id']]
                rule = item.get('format', spec['format'])
                body = ('[' + format_value(values['ci_lo'], rule) + ', ' + format_value(values['ci_hi'], rule) + ']'
                        if item.get('ci') else format_value(values['value'], rule))
                lines.append(item['prefix'] + body + item['suffix'])
            (temporary / name).write_text(''.join(lines))
        (temporary / 'source_audit.json').write_text(json.dumps(audit, indent=2) + '\n')
        (temporary / 'computation_hashes.json').write_text(json.dumps(dict(schema_version=1, specs_sha256=digest(specs_path), protocol_sha256=digest(protocol), sources=computer.sources, outputs={p.name: digest(p) for p in temporary.iterdir()}), indent=2) + '\n')
        os.rename(temporary, out)
    except BaseException:
        shutil.rmtree(temporary); raise
    return len(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', required=True, type=Path)
    parser.add_argument('--specs', type=Path, default=PACKAGE / 'ledger_specs.json')
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--protocol', type=Path, default=Path(os.environ.get('FIN516_PROTOCOL', PACKAGE / 'pipeline/protocol.json')))
    parser.add_argument('--paper', type=Path, default=PACKAGE / 'paper')
    args = parser.parse_args()
    print('Computed ledger keys:', recompute(args.results, args.specs, args.out, args.protocol, args.paper))


if __name__ == '__main__': main()
