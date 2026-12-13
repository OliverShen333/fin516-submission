"""Check delivery scope, paper label coverage, exact numeric strings and ledger consistency."""
from pathlib import Path
import argparse
import ast
import csv
import hashlib
import io
import json
import re
import sys
import subprocess

P = Path(__file__).resolve().parent
ROOT = P.parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--paper-dir', type=Path, default=P / 'paper',
                    help='Paper tree whose current labels and sources must match the manifest')
args = parser.parse_args()
CJK = re.compile(r'[\u2e80-\u2fff\u3040-\u30ff\u3100-\u312f\u31a0-\u31bf\u3400-\u9fff\uf900-\ufaff\U00020000-\U0002fa1f]')
PERSONAL = re.compile('/' + r'(?:home|scratch)/')
errors = []
subprocess.run([sys.executable, '-B', str(P / 'tests/frozen_sources_and_resume/test_frozen_sources.py')], check=True)
docs = [ROOT / 'README.md', *sorted(p for p in (ROOT / 'docs').rglob('*') if p.is_file())]
paths = [p for p in P.rglob('*') if p.is_file() and '_work' not in p.parts and '__pycache__' not in p.parts]
FORBIDDEN = re.compile('trans' + 'lat|' + 'eng' + 'lish', re.I)
SUFFIX = re.compile('_' + 'en' + r'(?=\W|$)', re.I)
if not (ROOT / 'docs/INDEX.md').is_file():
    errors.append('Missing public documentation entry point: docs/INDEX.md')
for p in paths + docs:
    if p.suffix != '.md':
        continue
    for link in re.findall(r'\[[^\]]*\]\(([^)]+)\)', p.read_text()):
        if link.startswith(('https:', 'http:', 'mailto:', '#')):
            continue
        target = link.split('#', 1)[0]
        if target and not (p.parent / target).exists():
            errors.append(f'Broken documentation link: {p.relative_to(ROOT)}: {link}')
for base in (P, ROOT / 'docs'):
    for directory in (p for p in base.rglob('*') if p.is_dir()):
        relative = directory.relative_to(ROOT)
        if CJK.search(str(relative)) or FORBIDDEN.search(str(relative)) or SUFFIX.search(str(relative)):
            errors.append(f'Prohibited directory name: {relative}')
for p in paths + docs:
    relative = p.relative_to(ROOT)
    if CJK.search(str(relative)):
        errors.append(f'CJK filename: {relative}')
    if FORBIDDEN.search(str(relative)) or SUFFIX.search(str(relative)):
        errors.append(f'Prohibited wording in filename: {relative}')
    if p.suffix == '.pdf':
        s = subprocess.check_output(['gs', '-q', '-dNOPAUSE', '-dBATCH',
                                     '-sDEVICE=txtwrite', '-sOutputFile=-', str(p)], text=True)
    elif p.suffix == '.parquet':
        import pyarrow.parquet as pq
        table = pq.read_table(p)
        s = str(table.schema) + str(table.to_pylist()) + str(table.schema.metadata)
    elif p.suffix in ['.png','.zip','.whl']:
        continue
    else:
        try:
            s = p.read_text()
        except UnicodeDecodeError:
            errors.append(f'Unexpected binary file: {relative}')
            continue
    if CJK.search(s):
        errors.append(f'CJK content: {relative}')
    if FORBIDDEN.search(s) or SUFFIX.search(s):
        errors.append(f'Prohibited wording in content: {relative}')
    if p.suffix == '.json':
        decoded = str(json.loads(s))
        if CJK.search(decoded):
            errors.append(f'Escaped CJK content: {relative}')
        if FORBIDDEN.search(decoded) or SUFFIX.search(decoded):
            errors.append(f'Prohibited wording in JSON: {relative}')
    if p.is_relative_to(P) and PERSONAL.search(s):
        errors.append(f'Personal absolute path: {relative}')
    if p.suffix == '.py':
        try:
            ast.parse(s)
        except SyntaxError as e:
            errors.append(f'Python syntax: {relative}: {e}')

manifest = list(csv.DictReader((P / 'MANIFEST.csv').open()))
for r in manifest:
    for field in ['generator_script','inputs','output_file']:
        for item in r[field].split(';'):
            if item and item != 'UNVERIFIED' and not (ROOT / item).is_file():
                errors.append(f'Missing {field}: {r["paper_label"]}: {item}')


def sources(paper):
    """Follow input/include edges from main.tex; ignore unreferenced fragments."""
    found = {}

    def visit(path):
        path = path.resolve()
        if path in found:
            return
        text = re.sub(r'(?m)(?<!\\)%.*$', '', path.read_text())
        found[path] = text
        for relative in re.findall(r'\\(?:input|include)\{([^}]+)\}', text):
            child = paper / relative
            if not child.suffix:
                child = child.with_suffix('.tex')
            if child.is_file():
                visit(child)

    visit(paper / 'main.tex')
    return found


paper = args.paper_dir.resolve()
source_graph = sources(paper)
labels = set()
for text in source_graph.values():
    labels.update(re.findall(r'\\label\{((?:tab|fig):[^}]+)\}', text))
registered = {r['paper_label'] for r in manifest}
for label in sorted(labels - registered):
    errors.append('Missing paper object: ' + label)
for label in sorted({r for r in registered if r.startswith(('tab:', 'fig:'))} - labels):
    errors.append('Retired paper object remains in manifest: ' + label)
for p in (P / 'code').glob('*/README.md'):
    for value in re.findall(r'`(code/[^`]+\.py)`', p.read_text()):
        if not (P / value).is_file():
            errors.append(f'Stage README names a missing script: {value}')

def numeric(v):
    try:
        float(v)
        return True
    except ValueError:
        return False

# Hash the original numeric column strings, preserving their exact decimal form.
checks = json.loads((P / 'numeric_reconciliation.json').read_text())
for entry in checks:
    with (P / entry['copy']).open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    payload = '\n'.join('\x1f'.join(r[c] for c in entry['numeric_columns']) for r in rows).encode()
    if hashlib.sha256(payload).hexdigest() != entry['numeric_sha256']:
        errors.append('Numeric strings changed: ' + entry['copy'])
ledger = {r['id']: r for r in csv.DictReader((P / 'paper/ledger/ledger.csv').open())}
reference = json.loads((P / 'ledger_numeric_reference.json').read_text())
for rid, cells in reference.items():
    if rid not in ledger or any(ledger[rid][k] != v for k, v in cells.items()):
        errors.append('Ledger value changed: ' + rid)
active = set()
for text in source_graph.values():
    active.update(re.findall(r'\\(?:num|ci)\{([^}]+)\}', text))
active.discard('#1')  # macro declaration, not a manuscript use
if active - ledger.keys():
    errors.append('Cited ledger ids missing from copied register')
assert ledger['p92.posnet.maxn']['value'] == '85'
# Recompute the conclusion-bearing maximum from provided stored results.
with (P / 'stored_results/2026-12-05_net_returns_grid/tables/any_positive_net.csv').open() as f:
    maximum = max(float(r['n']) for r in csv.DictReader(f) if float(r['L']) >= 1)
if maximum != float(ledger['p92.posnet.maxn']['value']):
    errors.append('Stored grid does not reproduce p92.posnet.maxn')
for relative, digest in json.loads((P / 'paper_source_reference.json').read_text()).items():
    if hashlib.sha256((P / relative).read_bytes()).hexdigest() != digest:
        errors.append('Copied paper source changed: ' + relative)
if errors:
    print('\n'.join(errors), file=sys.stderr)
    raise SystemExit(1)
print(f'PASS: {len(paths)} package files; {len(docs)} public documents; '
      f'{len(labels)} paper labels; {len(manifest)} manifest rows; '
      f'{len(checks)} numeric CSV checks; {len(reference)} unchanged ledger rows; p92 maximum = {maximum:g}')
print('PASS: delivery scope has zero CJK characters and zero prohibited wording in paths and content')
