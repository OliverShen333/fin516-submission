#!/usr/bin/env python3
"""Summarise the cell table written by compare_results.py (cells.csv.gz).

Counts the numeric cells (reference and new value both parse as finite or non-finite
floats), the numeric cells outside an absolute-plus-relative band
|new - reference| <= atol + rtol * |reference|, the largest absolute and relative
differences, and the non-numeric cells by source file. The band is a parameter; the
script does not apply the class tolerances of comparison_tolerances.json.
With --summary-only the counts follow the status column of cells.csv.gz: PASS (identical, or within tolerance or
normalized), INFO (informational cells, by class) and FAIL.

Usage: python summarize_comparison.py CELLS_CSV_GZ [--atol 1e-9] [--rtol 1e-8] [--list-outside N]
"""
import argparse
import collections
import csv
import gzip
import math
import sys
from decimal import Decimal

csv.field_size_limit(sys.maxsize)


def number(text):
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def cell_identical(left_text, right_text):
    """True when the two texts are equal, or both are NaN, or both are the same decimal number."""
    if left_text == right_text:
        return True
    ref, new = number(left_text), number(right_text)
    if ref is None or new is None:
        return False
    if math.isnan(ref) and math.isnan(new):
        return True
    if math.isnan(ref) or math.isnan(new) or math.isinf(ref) or math.isinf(new):
        return shape(ref) == shape(new)
    return Decimal(left_text) == Decimal(right_text)


def shape(value):
    """Class of a non-finite or finite value: NaN, signed infinity or finite."""
    if math.isnan(value):
        return 'nan'
    if math.isinf(value):
        return 'inf+' if value > 0 else 'inf-'
    return 'finite'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('cells', help='cells.csv.gz from the comparison output')
    parser.add_argument('--atol', type=float, default=1e-9)
    parser.add_argument('--rtol', type=float, default=1e-8)
    parser.add_argument('--list-outside', type=int, default=20, help='number of numeric cells outside the band to print')
    parser.add_argument('--summary-only', action='store_true', help='show counts by status: identical, within tolerance or normalized, informational, failed')
    args = parser.parse_args(argv)
    total = numeric = outside = outside_atol = 0
    max_abs = max_rel = 0.0
    nonnumeric = collections.Counter()
    nonnumeric_equal = 0
    numeric_equal = 0
    examples = []
    informational = collections.Counter()
    status_counts = collections.Counter()
    identical = collections.Counter()
    with gzip.open(args.cells, 'rt', newline='') as handle:
        for row in csv.DictReader(handle):
            total += 1
            status = row.get('status', '')
            status_counts[status] += 1
            if status == 'PASS' and cell_identical(row['reference'], row['new']):
                identical['PASS'] += 1
            if status == 'INFO':
                informational[row.get('tolerance', '')] += 1
            left_text, right_text = row['reference'], row['new']
            ref, new = number(left_text), number(right_text)
            if ref is None or new is None:
                if left_text == right_text:
                    nonnumeric_equal += 1
                else:
                    nonnumeric[row['source']] += 1
                continue
            numeric += 1
            if args.summary_only:
                if (left_text == right_text or (math.isnan(ref) and math.isnan(new))
                        or (ref == new and Decimal(left_text) == Decimal(right_text))):
                    numeric_equal += 1
                continue
            if math.isnan(ref) and math.isnan(new):
                continue
            if math.isnan(ref) or math.isnan(new) or math.isinf(ref) or math.isinf(new):
                if shape(ref) != shape(new):
                    outside += 1
                    outside_atol += 1
                    if len(examples) < args.list_outside:
                        examples.append((row['source'], row['key'], row['column'], row['reference'], row['new']))
                continue
            delta = abs(new - ref)
            max_abs = max(max_abs, delta)
            if ref != 0:
                max_rel = max(max_rel, delta / abs(ref))
            if delta > args.atol:
                outside_atol += 1
            if delta > args.atol + args.rtol * abs(ref):
                outside += 1
                if len(examples) < args.list_outside:
                    examples.append((row['source'], row['key'], row['column'], row['reference'], row['new']))
    if args.summary_only:
        text_differing = sum(nonnumeric.values())
        passed = status_counts['PASS']
        same = identical['PASS']
        failed = status_counts['FAIL']
        info_total = sum(informational.values())
        print(f'  Cells compared   : {total:,} ({same:,} identical, {passed - same:,} within tolerance or normalized, '
              f'{info_total:,} informational, {failed:,} failed)')
        print(f'  PASS, identical  : {same:,}')
        print(f'  PASS, not byte-identical (within tolerance or normalized): {passed - same:,}')
        print(f'  informational cells: {info_total:,} (listed, not counted as failed)')
        for name, count in sorted(informational.items()):
            print(f'    {name}: {count:,}')
        print(f'  FAIL             : {failed:,}')
        print(f'  Numeric cells    : {numeric_equal:,} equal, {numeric - numeric_equal:,} differing as text')
        print(f'  Non-numeric cells: {nonnumeric_equal:,} equal, {text_differing:,} differing as text')
        return
    print(f'cells: {total}')
    print(f'informational cells: {sum(informational.values())}')
    print(f'numeric cells: {numeric}')
    print(f'non-numeric cells, equal text: {nonnumeric_equal}')
    print(f'non-numeric cells, different text: {sum(nonnumeric.values())}')
    print(f'numeric cells outside |new-ref| <= {args.atol:g} + {args.rtol:g}*|ref|: {outside}')
    print(f'numeric cells outside |new-ref| <= {args.atol:g}: {outside_atol}')
    print(f'largest absolute difference over numeric cells: {max_abs:.6g}')
    print(f'largest relative difference over numeric cells (reference != 0): {max_rel:.6g}')
    if nonnumeric:
        print('non-numeric cells with different text, by source:')
        for source, count in nonnumeric.most_common():
            print(f'  {count:8d}  {source}')
    for example in examples:
        print('outside band:', *example)


if __name__ == '__main__':
    main()
