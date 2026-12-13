"""Regenerate the object manifest from current TeX, the source-map table (sections/appendix_sources.tex) and the ledger.

Run after compiling the selected paper so build/main.aux supplies page numbers.
No manuscript or result is modified. Missing provenance is marked UNVERIFIED.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import re

PACKAGE = Path(__file__).resolve().parent
ROOT = PACKAGE.parent
FIELDS = ['paper_label', 'number', 'location', 'generator_script', 'inputs',
          'ledger_prefix', 'output_file', 'stage', 'runtime_class', 'status']


def sources(paper):
    """Follow input/include edges; ignore retired and unreferenced fragments."""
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


def generate(paper, output):
    texts = sources(paper)
    label_files = {label: path for path, text in texts.items()
                   for label in re.findall(r'\\label\{((?:tab|fig):[^}]+)\}', text)}
    aux = paper / 'build/main.aux'
    aux_text = aux.read_text() if aux.exists() else ''
    positions = {label: (number, page) for label, number, page in re.findall(
        r'\\newlabel\{((?:tab|fig):[^}]+)\}\{\{([^}]+)\}\{([^}]+)\}', aux_text)}
    appendix = paper / 'sections/appendix_sources.tex'
    appendix_text = appendix.read_text()
    make_all = (ROOT / 'paper/figures/make_all.sh').read_text()
    ledger = list(csv.DictReader((PACKAGE / 'paper/ledger/ledger.csv').open()))
    ledger_by_id = {r['id']: r for r in ledger}
    # Reuse no object counts or hand-maintained row list. Input paths come from
    # the actual source-map appendix, with abbreviated siblings resolved locally.
    appendix_rows = {}
    for line in appendix_text.splitlines():
        if ' & ' not in line:
            continue
        cells = line.split(' & ', 2)
        for label in re.findall(r'\\ref\{((?:tab|fig):[^}]+)\}', cells[0]):
            appendix_rows[label] = cells

    def copied_input(value, parent):
        if value.startswith('paper/'):
            candidate = PACKAGE / value
        elif value.startswith('code/'):
            return None, parent  # Raw computation provenance, not an asset input.
        elif '/' in value:
            candidate = PACKAGE / 'stored_results' / value
            parent = candidate.parent
        elif parent:
            candidate = parent / value
        else:
            return None, parent
        if candidate.is_file():
            return str(candidate.relative_to(ROOT)), parent
        return None, parent

    rows = []
    for label, path in label_files.items():
        relative = path.relative_to(paper)
        package_source = 'replication/paper/' + relative.as_posix()
        mapping = appendix_rows.get(label)
        generator, prefixes, inputs, outputs = package_source, [], [], []
        verified = True
        if mapping:
            generators = re.findall(r'\\path\{([^}]+\.py)\}', mapping[1])
            if generators:
                generator = 'replication/code/06_paper_assets/figures/' + generators[0]
                verified &= Path(generators[0]).stem in make_all
            prefixes = [p for p in re.findall(r'\\path\{([^}]+)\}', mapping[1])
                        if not p.endswith(('.py', '.tex')) and '.' in p]
            parent = None
            for value in re.findall(r'\\path\{([^}]+)\}', mapping[2]):
                if not value.endswith(('.csv', '.json', '.parquet')):
                    continue
                item, parent = copied_input(value, parent)
                if item:
                    inputs.append(item)
                elif not value.startswith('code/') and not value.endswith('.pdf'):
                    verified = False
        elif label != 'tab:sources':
            verified = False
        if prefixes:
            inputs.insert(0, 'replication/paper/ledger/ledger.csv')
        if not inputs:
            inputs.append(package_source)
        if label.startswith('fig:'):
            text = texts[path]
            # The figure block containing the label names its rendered output.
            block = next((b for b in re.findall(r'\\begin\{figure\}(.*?)\\end\{figure\}', text, re.S)
                          if '\\label{' + label + '}' in b), '')
            outputs = ['replication/paper/' + name for name in
                       re.findall(r'\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}', block)]
        elif relative.parts[0] == 'tables':
            outputs = [package_source]
        else:
            block = next((b for b in re.findall(r'\\begin\{table\}(.*?)\\end\{table\}', texts[path], re.S)
                          if '\\label{' + label + '}' in b), '')
            outputs = ['replication/paper/' + name + ('' if name.endswith('.tex') else '.tex')
                       for name in re.findall(r'\\input\{(tables/[^}]+)\}', block)]
        if not outputs:
            outputs = [package_source]
        number, page = positions.get(label, ('UNVERIFIED', 'UNVERIFIED'))
        verified &= number != 'UNVERIFIED'
        rows.append(dict(zip(FIELDS, [label, ('Table ' if label.startswith('tab:') else 'Figure ') + number,
            f'page {page}; paper/{relative.as_posix()}', generator, ';'.join(dict.fromkeys(inputs)),
            ';'.join(prefixes), ';'.join(outputs), '06_paper_assets', 'seconds; PDF compilation minutes',
            'VERIFIED source mapping' if verified else 'UNVERIFIED source mapping or compiled location'])))

    active_ids = set()
    for text in texts.values():
        active_ids.update(re.findall(r'\\(?:num|ci)\{([^}]+)\}', text))
    active_ids.discard('#1')  # Macro declaration, not a manuscript use.
    (output.parent / 'active_ledger_ids.txt').write_text('\n'.join(sorted(active_ids)) + '\n')
    families = {}
    for rid in sorted(active_ids):
        if rid not in ledger_by_id:
            raise ValueError('Active ledger id missing from package: ' + rid)
        family = '.'.join(rid.split('.')[:2])
        families.setdefault(family, []).append(rid)
    for family, ids in sorted(families.items()):
        inputs = ['replication/paper/ledger/ledger.csv']
        sections = []
        for rid in ids:
            row = ledger_by_id[rid]
            sections.append(row['section'])
            for value in row['source_path'].split(';'):
                value = value.strip().removeprefix('results/')
                item, _ = copied_input(value, None)
                if item:
                    inputs.append(item)
        rows.append(dict(zip(FIELDS, ['ledger:' + family, 'in-text number family',
            '; '.join(dict.fromkeys(sections)), 'replication/rebuild_ledger.py',
            ';'.join(dict.fromkeys(inputs)), family + '.*', 'replication/paper/ledger/ledger_macros.tex',
            '06_paper_assets', 'seconds; frozen ledger values',
            'VERIFIED frozen values; raw estimator provenance in ledger'])))
    with output.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    # Digest the real source graph, not a fixed appendix table count.
    metadata = dict(aux_sha256=hashlib.sha256(aux_text.encode()).hexdigest(),
                    appendix_sha256=hashlib.sha256(appendix.read_bytes()).hexdigest(),
                    make_all_sha256=hashlib.sha256((ROOT / 'paper/figures/make_all.sh').read_bytes()).hexdigest(),
                    source_sha256={str(p.relative_to(paper)): hashlib.sha256(p.read_bytes()).hexdigest()
                                   for p in texts if 'ledger' not in p.parts and p.name != 'preamble_numbers.tex'},
                    paper_objects=len(label_files), ledger_families=len(families))
    (output.parent / 'manifest_sources.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(f'Generated {len(rows)} rows: {len(label_files)} objects, {len(families)} ledger families')
    for row in rows:
        if row['status'].startswith('UNVERIFIED'):
            print(row['status'] + ': ' + row['paper_label'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--paper-dir', type=Path, default=ROOT / 'paper',
                        help='Compiled paper source tree; defaults to repository paper/')
    parser.add_argument('--output', type=Path, default=PACKAGE / 'MANIFEST.csv')
    args = parser.parse_args()
    generate(args.paper_dir.resolve(), args.output.resolve())
