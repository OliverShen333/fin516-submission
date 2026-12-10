"""Independently compare every numeric CSV cell with its original source.

The originals are needed only for this audit, never for the Path A rebuild.
Numeric cells in mixed-type columns are included; exact decimal text is checked.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import json

PACKAGE = Path(__file__).resolve().parent


def numeric(value):
    try:
        float(value)
        return bool(value.strip())
    except ValueError:
        return False


def audit(root):
    report = []
    for entry in json.loads((PACKAGE / 'numeric_reconciliation.json').read_text()):
        original, copied = root / entry['original'], PACKAGE / entry['copy']
        with original.open(encoding='utf-8-sig', newline='') as stream:
            reader = csv.DictReader(stream)
            before, fields = list(reader), reader.fieldnames
        with copied.open(encoding='utf-8-sig', newline='') as stream:
            reader = csv.DictReader(stream)
            after, copied_fields = list(reader), reader.fieldnames
        assert fields == copied_fields and len(before) == len(after), entry['copy']
        original_numeric, copied_numeric, changes = [], [], {}
        for index, (a, b) in enumerate(zip(before, after)):
            for column in fields:
                if numeric(a[column]) or numeric(b[column]):
                    assert a[column].encode() == b[column].encode(), (entry['copy'], index, column)
                    original_numeric.append(f'{index}:{column}:{a[column]}')
                    copied_numeric.append(f'{index}:{column}:{b[column]}')
                elif a[column] != b[column]:
                    changes[column] = changes.get(column, 0) + 1
        a = '\n'.join(original_numeric).encode()
        b = '\n'.join(copied_numeric).encode()
        assert a == b
        report.append(dict(original=entry['original'], copy=entry['copy'], rows=len(before),
                           numeric_cells=len(original_numeric), numeric_sha256=hashlib.sha256(a).hexdigest(),
                           numeric_bytes_identical=True, changed_text_columns=changes))
    original_ledger = {row['id']: row for row in csv.DictReader((root / 'paper/ledger/ledger.csv').open())}
    copied_ledger = list(csv.DictReader((PACKAGE / 'paper/ledger/ledger.csv').open()))
    columns = ['value', 'unit', 'ci_lo', 'ci_hi', 'display', 'fmt', 'macro']
    for row in copied_ledger:
        assert all(row[column] == original_ledger[row['id']][column] for column in columns), row['id']
    # Disclosure markers used by generators depend on the same numerical rule.
    grid = '2026-12-05_net_returns_grid/tables/'
    labels = []
    for filename in ['gross_net_grid.csv', 'any_positive_net.csv']:
        before = list(csv.DictReader((root / 'results' / grid / filename).open()))
        after = list(csv.DictReader((PACKAGE / 'stored_results' / grid / filename).open()))
        for old, new in zip(before, after):
            small = float(new['n']) < 1000
            assert bool(old['disclosure_label']) == small == bool(new['disclosure_label'])
        labels.append(dict(file=grid + filename, rows=len(after), marker_predicate_identical=True))
    maximum = max(float(row['n']) for row in after if float(row['L']) >= 1)
    assert maximum == float(original_ledger['p92.posnet.maxn']['value']) == 85
    drill = '2026-12-06_oos2026_run/tables/trading_drill.csv'
    before = list(csv.DictReader((root / 'results' / drill).open()))
    after = list(csv.DictReader((PACKAGE / 'stored_results' / drill).open()))
    def eligible(row):
        return (row['scope'] == 'pooled' and row['month'] == 'ALL' and row['L'] != '0'
                and row['scenario'] != 'gross' and row['disclosure'] == 'evidence_eligible')
    assert [eligible(row) for row in before] == [eligible(row) for row in after]
    selected = [row for row in after if eligible(row)]
    recomputed = {'p58.oos.trade.cells.n': float(len(selected)),
                  'p58.oos.trade.cells.nonneg': float(sum(float(row['mean_hi']) >= 0 for row in selected)),
                  'p92.posnet.maxn': maximum}
    for rid, value in recomputed.items():
        assert value == float(original_ledger[rid]['value'])
    labels.append(dict(file=drill, rows=len(after), evidence_eligible_predicate_identical=True))
    return dict(csv_files=len(report), numeric_cells=sum(r['numeric_cells'] for r in report),
                unchanged_ledger_rows=len(copied_ledger), unchanged_ledger_fields=columns,
                p92_posnet_maxn=maximum, recomputed_ledger_values=recomputed,
                marker_checks=labels, files=report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--original-root', type=Path, default=PACKAGE.parent)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.original_root.resolve())
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(f"PASS: {result['csv_files']} CSVs; {result['numeric_cells']} numeric cells; "
          f"{result['unchanged_ledger_rows']} ledger rows; marker predicates identical; p92 maximum = 85")
