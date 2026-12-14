"""Paper-precision verdict: an INFORMATIONAL third reporting layer of the comparison stage.

Read-only. Writes paper_precision.json and paper_precision.txt next to comparison.json.
It never imports or edits compare_results.py, never changes its verdict, and
its PASS or FAIL is never merged with that verdict.

It is a reporting device, not a tolerance. It checks four
textual conditions on the finished run:
  1. every number macro defined by the rebuilt paper exists in the delivered macro files with
     identical text;
  2. every table file that the rebuilt paper inputs is byte-identical to the delivered one;
  3. every figure PDF that the rebuilt paper includes is identical to the delivered one after
     removing creation time, modification time and file ID (or its pixel comparison shows 0
     changed pixels, when the PDF comparison recorded one);
  4. the rebuilt PDF has the same page count as the delivered one, no page with a text
     difference and 0 changed pixels.
What a PASS shows: the paper a reader sees is textually identical to the delivered paper.
What it does not show: bit-for-bit reproduction of the result files, equality of values that no
printed string depends on, or anything about delivered files without a counterpart.
"""
import argparse
import csv
import gzip
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

MACRO_FILES = ['ledger/ledger_macros.tex', 'ledger/p47_macros.tex', 'ledger/p48_macros.tex',
               'ledger_ci_macros.tex', 'ledger/ledger_ci_macros.tex']
MACRO = re.compile(r'\\gdef\\csname (.+?)\\endcsname\{(.*)\}\s*$')
INPUT = re.compile(r'\\input\{(tables/[^}]+)\}')
GRAPHIC = re.compile(r'\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}')
LABEL = 'INFORMATIONAL. Not a tolerance. Never merged with the cell comparison verdict.'
LIMITS = [
    'It does not show bit-for-bit reproduction: result files can differ in their last digits (see comparison.json).',
    'It tests textual identity of the printed strings, which is stronger than agreement within rounding, but only for the values the paper prints.',
    'It covers only what the paper contains; result files without a delivered counterpart are not examined.',
    'Literal numerals typed into the LaTeX sources are the same source on both sides and are listed in numeric_literal_audit.json, not recomputed.',
    'Pixel identity cannot see a change smaller than one pixel at the comparison resolution.',
]


def macros(root, names):
    found = {}
    for name in names:
        path = Path(root) / name
        if path.is_file():
            for line in path.read_text(errors='replace').splitlines():
                match = MACRO.search(line)
                if match:
                    found[match.group(1)] = match.group(2)
    return found


def paper_text(root):
    root = Path(root)
    files = list(root.glob('sections/*.tex')) + [root / 'main.tex', root / 'preamble_numbers.tex']
    return '\n'.join(path.read_text(errors='replace') for path in files if path.is_file())


def normalised(path):
    data = Path(path).read_bytes()
    data = re.sub(rb'/(CreationDate|ModDate)\s*\([^)]*\)', b'', data)
    data = re.sub(rb'/ID\s*\[[^\]]*\]', b'', data)
    data = re.sub(rb'<xmp:(CreateDate|ModifyDate|MetadataDate)>[^<]*</xmp:\1>', b'', data)
    data = re.sub(rb'uuid:[0-9a-fA-F\-]+', b'', data)
    return hashlib.sha256(data).hexdigest()


def macro_condition(reference, new):
    delivered, rebuilt = macros(reference, MACRO_FILES), macros(new, MACRO_FILES)
    missing = sorted(set(rebuilt) - set(delivered))
    different = sorted(name for name in set(rebuilt) & set(delivered) if rebuilt[name] != delivered[name])
    items = [dict(item=name, problem='not defined in the delivered macros') for name in missing]
    items += [dict(item=name, problem='text differs', delivered=delivered[name], rebuilt=rebuilt[name]) for name in different]
    return dict(name='number macros', checked=len(rebuilt), identical=len(rebuilt) - len(items), failures=items,
                delivered_macros=len(delivered), passed=bool(rebuilt) and not items)


def table_condition(reference, new, text):
    included = sorted(set(INPUT.findall(text)))
    items = []
    for target in included:
        old, fresh = Path(reference) / (target + '.tex'), Path(new) / (target + '.tex')
        if not old.is_file():
            items.append(dict(item=target, problem='missing in the delivered paper'))
        elif not fresh.is_file():
            items.append(dict(item=target, problem='missing in the rebuilt paper'))
        elif old.read_bytes() != fresh.read_bytes():
            items.append(dict(item=target, problem='bytes differ'))
    return dict(name='table files input by the paper', checked=len(included), identical=len(included) - len(items),
                failures=items, passed=bool(included) and not items)


def figure_condition(reference, new, text, pdf):
    included = sorted(set(GRAPHIC.findall(text)))
    pixels = (pdf or {}).get('figures') or {}
    items = []
    for target in included:
        old, fresh = Path(reference) / target, Path(new) / target
        if not old.is_file() or not fresh.is_file():
            items.append(dict(item=target, problem='missing in the delivered paper' if not old.is_file() else 'missing in the rebuilt paper'))
        elif normalised(old) != normalised(fresh):
            measured = pixels.get(Path(target).name) or pixels.get(target)
            if not (measured and measured.get('same_shape') and measured.get('changed_pixels') == 0):
                items.append(dict(item=target, problem='differs after removing creation time and file ID'))
    return dict(name='figure PDFs included by the paper', checked=len(included), identical=len(included) - len(items),
                failures=items, passed=bool(included) and not items)


def pdf_condition(pdf):
    if not pdf:
        return dict(name='rebuilt PDF', checked=0, identical=0, failures=[dict(item='pdf_comparison/comparison.json', problem='absent')], passed=False)
    items = []
    pages = pdf.get('pages') or []
    if len(pages) != 2 or pages[0] != pages[1]:
        items.append(dict(item='page count', problem='differs', pages=pages))
    if pdf.get('text_different_pages'):
        items.append(dict(item='text', problem='pages with text differences', pages=pdf['text_different_pages']))
    pixels = pdf.get('page_pixels') or {}
    changed = sorted(number for number, value in pixels.items() if not value.get('same_shape') or value.get('changed_pixels'))
    if changed:
        items.append(dict(item='pixels', problem='pages with changed pixels or a different shape', pages=changed))
    if not pixels:
        items.append(dict(item='pixels', problem='no pixel comparison recorded'))
    return dict(name='rebuilt PDF', checked=len(pixels), identical=len(pixels) - len(changed), pages=pages, failures=items,
                passed=not items)


def classify(comparison_dir, classes):
    """Count the cells of cells.csv.gz that are informational or fail, by documented class, for reporting only."""
    path = Path(comparison_dir) / 'cells.csv.gz'
    result = dict(available=path.is_file(), classes=[], unclassified_failures=None, failures=None, informational=None)
    if not path.is_file():
        return result
    csv.field_size_limit(10**9)

    def matches(rule, row):
        for field in ('source', 'column', 'reference', 'new'):
            if field in rule:
                wanted = rule[field]
                value = row['reference' if field == 'reference' else field]
                if value not in (wanted if isinstance(wanted, list) else [wanted]):
                    return False
        return True

    counts, infos, total, info_total, left, examples = Counter(), Counter(), 0, 0, 0, []
    with gzip.open(path, 'rt', newline='') as stream:
        for row in csv.DictReader(stream):
            if row['status'] not in ('FAIL', 'INFO'):
                continue
            failing = row['status'] == 'FAIL'
            total += failing
            info_total += not failing
            for entry in classes['classes']:
                if any(matches(rule, row) for rule in entry['match']):
                    (counts if failing else infos)[entry['id']] += 1
                    break
            else:
                if not failing:
                    continue
                left += 1
                if len(examples) < 20:
                    examples.append(dict(source=row['source'], key=row['key'][:120], column=row['column'], reference=row['reference'][:60], new=row['new'][:60]))
    result.update(failures=total, informational=info_total, unclassified_failures=left, unclassified_examples=examples,
                  classes=[dict(id=e['id'], title=e['title'], cells=counts[e['id']], informational=infos[e['id']])
                           for e in classes['classes']])
    return result


def read_json(path):
    path = Path(path)
    return json.loads(path.read_text()) if path.is_file() else None


def build(reference, new, pdf_json, comparison_dir, classes_path):
    text = paper_text(new)
    pdf = read_json(pdf_json)
    conditions = [macro_condition(reference, new), table_condition(reference, new, text),
                  figure_condition(reference, new, text, pdf), pdf_condition(pdf)]
    comparison = read_json(Path(comparison_dir) / 'comparison.json') or {}
    summary = comparison.get('summary') or {}
    verdict = dict(status=summary.get('status'), failed=summary.get('failed'))
    classes = read_json(classes_path)
    return dict(label=LABEL, verdict='PASS' if all(c['passed'] for c in conditions) else 'FAIL',
                conditions=conditions, comparison_verdict=verdict,
                known_failure_classes=classify(comparison_dir, classes), classification_file=str(classes_path),
                what_it_does_not_show=LIMITS)


def text_report(result):
    lines = ['Paper-precision verdict: ' + result['verdict'], result['label'], '']
    for condition in result['conditions']:
        lines.append('%s: %s (%d of %d identical)' % (condition['name'], 'PASS' if condition['passed'] else 'FAIL',
                                                        condition['identical'], condition['checked']))
        for item in condition['failures'][:200]:
            lines.append('  - ' + json.dumps(item))
    lines += ['', 'Cell comparison verdict as recorded by compare_results.py (not altered here): ' + json.dumps(result['comparison_verdict'])]
    known = result['known_failure_classes']
    if known['available']:
        lines.append('Cells outside their class tolerance covered by the documented non-numerical classes (reporting only, no verdict is changed): %d of %d; the other %d are not in these classes (see comparison.json).' % (
            known['failures'] - known['unclassified_failures'], known['failures'], known['unclassified_failures']))
        lines.append('informational cells: %d' % known['informational'])
        for entry in known['classes']:
            lines.append('  %s: %d outside tolerance, %d informational - %s' % (entry['id'], entry['cells'], entry['informational'], entry['title']))
    lines += ['', 'What this verdict does not show:'] + ['  - ' + limit for limit in result['what_it_does_not_show']]
    return '\n'.join(lines) + '\n'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--reference-paper', required=True, type=Path, help='delivered paper tree (replication/paper)')
    parser.add_argument('--new-paper', required=True, type=Path, help='rebuilt paper tree (render/paper)')
    parser.add_argument('--pdf-comparison', required=True, type=Path, help='comparison.json of compare_paper_build.py')
    parser.add_argument('--comparison-dir', required=True, type=Path, help='output directory of compare_results.py (receives the two new files)')
    parser.add_argument('--classes', type=Path, default=Path(__file__).with_name('comparison_known_classes.json'))
    args = parser.parse_args(argv)
    result = build(args.reference_paper, args.new_paper, args.pdf_comparison, args.comparison_dir, args.classes)
    args.comparison_dir.mkdir(parents=True, exist_ok=True)
    (args.comparison_dir / 'paper_precision.json').write_text(json.dumps(result, indent=2) + '\n')
    (args.comparison_dir / 'paper_precision.txt').write_text(text_report(result))
    print('Paper-precision verdict (informational):', result['verdict'])
    return 0


if __name__ == '__main__':
    sys.exit(main())
