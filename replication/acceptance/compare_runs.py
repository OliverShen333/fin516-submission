#!/usr/bin/env python3
"""Bit-identity and numeric comparison of two finished run roots (stdlib only).

usage: compare_runs.py RUN_A RUN_B OUT.json

Compares, for every file below RUN/results (generated results, ledger, macros):
  * identical bytes (sha256);
  * otherwise a cell-wise comparison for csv, gz-csv and json files: cells that are identical text,
    equal numbers with different text, numbers within 1e-12 (absolute or relative), within the frozen
    v3 analytic band (1e-9 + 1e-8*|a|), or outside it; non-numeric differences; shape differences.
Also compares: ledger rows by id (value, ci_lo, ci_hi), the number macros of the rebuilt paper
(RUN/render/paper/ledger/*.tex if present), and the comparison cells of work/comparison/cells.csv.gz
(status per source/key/column and the v3 and v4 status counts).
Run-specific files (logs, receipts, locks) are not compared.
"""
import csv
import gzip
import hashlib
import json
import math
import os
import re
import sys
from collections import Counter, defaultdict

csv.field_size_limit(10**9)
A, B, OUT = sys.argv[1:4]


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def num(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except Exception:
        return None


def cmp_cell(a, b, tally):
    if a == b:
        tally['identical_text'] += 1
        return
    x, y = num(a), num(b)
    if x is None or y is None:
        tally['non_numeric_difference'] += 1
        return
    d = abs(x - y)
    if d == 0:
        tally['equal_number_different_text'] += 1
    elif d <= 1e-12 or d <= 1e-12 * abs(x):
        tally['numeric_within_1e-12'] += 1
    elif d <= 1e-9 + 1e-8 * abs(x):
        tally['numeric_within_v3_band'] += 1
    else:
        tally['numeric_outside_v3_band'] += 1


def rows_of(path):
    opener = gzip.open if path.endswith('.gz') else open
    with opener(path, 'rt', newline='') as f:
        return list(csv.reader(f))


def flat_json(o, prefix=''):
    if isinstance(o, dict):
        for k in sorted(o):
            yield from flat_json(o[k], prefix + '/' + str(k))
    elif isinstance(o, list):
        for i, v in enumerate(o):
            yield from flat_json(v, prefix + '[' + str(i) + ']')
    else:
        yield prefix, '' if o is None else str(o)


def files(root):
    out = {}
    base = os.path.join(root, 'results')
    for dp, dn, fn in os.walk(base):
        for x in fn:
            p = os.path.join(dp, x)
            if os.path.islink(p):
                continue
            out[os.path.relpath(p, base)] = p
    return out


fa, fb = files(A), files(B)
summary = dict(files_only_in_a=sorted(set(fa) - set(fb)), files_only_in_b=sorted(set(fb) - set(fa)))
byte_same, differing = [], []
cell_tally = Counter()
per_file = {}
for rel in sorted(set(fa) & set(fb)):
    if sha(fa[rel]) == sha(fb[rel]):
        byte_same.append(rel)
        continue
    t = Counter()
    try:
        if rel.endswith(('.csv', '.csv.gz')):
            ra, rb = rows_of(fa[rel]), rows_of(fb[rel])
            if len(ra) != len(rb):
                t['shape_row_count_differs'] += 1
            for r1, r2 in zip(ra, rb):
                if len(r1) != len(r2):
                    t['shape_column_count_differs'] += 1
                    continue
                for c1, c2 in zip(r1, r2):
                    cmp_cell(c1, c2, t)
        elif rel.endswith('.json'):
            ja = dict(flat_json(json.load(open(fa[rel]))))
            jb = dict(flat_json(json.load(open(fb[rel]))))
            if set(ja) != set(jb):
                t['shape_keys_differ'] += 1
            for k in set(ja) & set(jb):
                cmp_cell(ja[k], jb[k], t)
        else:
            t['non_tabular_bytes_differ'] += 1
    except Exception as exc:
        t['unreadable:' + type(exc).__name__] += 1
    per_file[rel] = dict(t)
    differing.append(rel)
    for k, v in t.items():
        cell_tally[k] += v
summary.update(files_in_both=len(set(fa) & set(fb)), files_byte_identical=len(byte_same),
               files_differing=len(differing), cell_tally_in_differing_files=dict(cell_tally),
               differing_files_outside_v3_band=sorted(r for r, t in per_file.items()
                                                      if t.get('numeric_outside_v3_band') or any(k.startswith('shape') or k.startswith('unreadable') for k in t)),
               differing_files_text_only=sorted(r for r, t in per_file.items()
                                                if set(t) <= {'identical_text', 'non_numeric_difference', 'equal_number_different_text', 'non_tabular_bytes_differ'}))

# ledger rows
def ledger(root):
    p = os.path.join(root, 'results/ledger/ledger.csv')
    if not os.path.exists(p):
        return {}
    return {r['id']: r for r in csv.DictReader(open(p, newline=''))}


la, lb = ledger(A), ledger(B)
lt = Counter()
for k in sorted(set(la) & set(lb)):
    for c in ('value', 'ci_lo', 'ci_hi'):
        cmp_cell(la[k][c], lb[k][c], lt)
summary['ledger'] = dict(rows_a=len(la), rows_b=len(lb), only_a=len(set(la) - set(lb)), only_b=len(set(lb) - set(la)),
                         cell_tally=dict(lt),
                         rows_with_any_numeric_difference=sum(1 for k in set(la) & set(lb)
                                                              if any(num(la[k][c]) != num(lb[k][c]) for c in ('value', 'ci_lo', 'ci_hi'))))

# number macros of the rebuilt paper
def macros(root):
    out = {}
    d = os.path.join(root, 'results/ledger')
    for x in ('ledger_macros.tex', 'p47_macros.tex', 'p48_macros.tex', 'ledger_ci_macros.tex'):
        p = os.path.join(d, x)
        if os.path.exists(p):
            for m in re.finditer(r'\\(?:new|renew|provide)command\{?\\(\w+)\}?(?:\[\d\])?\{(.*)\}\s*$', open(p).read(), re.M):
                out[x + ':' + m.group(1)] = m.group(2)
    return out


ma, mb = macros(A), macros(B)
summary['macros'] = dict(a=len(ma), b=len(mb), identical=sum(1 for k in ma if ma[k] == mb.get(k)),
                         differing=sorted(k for k in ma if k in mb and ma[k] != mb[k])[:40])

# comparison cells
def comp(root):
    p = os.path.join(root, 'work/comparison/cells.csv.gz')
    if not os.path.exists(p):
        return None
    d = {}
    with gzip.open(p, 'rt', newline='') as f:
        for r in csv.DictReader(f):
            d[(r['source'], r['key'], r['column'])] = (r['v3_status'], r['v4_status'], r['new'])
    return d


ca, cb = comp(A), comp(B)
if ca is not None and cb is not None:
    st = Counter()
    for k in ca:
        if k not in cb:
            st['cell_only_in_a'] += 1
        elif ca[k][:2] == cb[k][:2]:
            st['same_v3_v4_status'] += 1
        else:
            st['status_changed'] += 1
        if k in cb:
            st['new_value_identical_text' if ca[k][2] == cb[k][2] else 'new_value_differs'] += 1
    st['cell_only_in_b'] = sum(1 for k in cb if k not in ca)
    summary['comparison_cells'] = dict(st, a_v3_fail=sum(1 for v in ca.values() if v[0] != 'PASS'),
                                       b_v3_fail=sum(1 for v in cb.values() if v[0] != 'PASS'),
                                       a_v4_fail=sum(1 for v in ca.values() if v[1] == 'FAIL'),
                                       b_v4_fail=sum(1 for v in cb.values() if v[1] == 'FAIL'))
json.dump(summary, open(OUT, 'w'), indent=1, default=str)
print(json.dumps({k: summary[k] for k in summary if k not in ('files_only_in_a', 'files_only_in_b')}, indent=1, default=str)[:6000])
