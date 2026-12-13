"""Ledger entry point; recompute by default, or explicitly replay stored formatting.

The regenerate(paper) function is retained solely for --mode stored regression.
"""
from pathlib import Path
import csv
import json
import re
import sys

package = Path(__file__).resolve().parent
sys.path.insert(0, str(package / 'code/06_paper_assets'))
from ledger_format import f


def regenerate(paper):
    rows = {r['id']: r for r in csv.DictReader((paper / 'ledger/ledger.csv').open())}
    updated = 0
    for name in ['ledger_macros.tex','p47_macros.tex','p48_macros.tex']:
        path = paper / 'ledger' / name
        original = path.read_bytes()
        lines = original.decode().splitlines(keepends=True)
        for i, line in enumerate(lines):
            m = re.match(r'(\\expandafter\\gdef\\csname )([^ ]+)(\\endcsname\{)(.*)(\}\n)', line)
            if not m:
                continue
            is_ci = m[2].startswith('ci:')
            rid = m[2].removeprefix('ci:').removeprefix('led:')
            if rid not in rows:
                continue
            row = rows[rid]
            if name in ['ledger_macros.tex','p47_macros.tex']:
                # The register stores this formatter's exact published string.
                if is_ci:
                    continue
                value = row['macro']
            elif is_ci:
                value = '[' + f(row['ci_lo'], rid, row['unit']) + ', ' + f(row['ci_hi'], rid, row['unit']) + ']'
            else:
                value = f(row['value'], rid, row['unit'])
            lines[i] = m[1] + m[2] + m[3] + value + m[5]
            updated += 1
        rebuilt = ''.join(lines).encode()
        assert rebuilt == original, 'Macro regeneration differs from the published definitions: ' + name
        path.write_bytes(rebuilt)
    return updated


if __name__ == '__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=['rerun','stored'],default='rerun')
    parser.add_argument('--paper',type=Path,default=package/'paper')
    parser.add_argument('--results',type=Path)
    parser.add_argument('--specs',type=Path,default=package/'ledger_specs.json')
    parser.add_argument('--protocol',type=Path)
    parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    if args.mode=='stored':
        print('Identical regenerated macro definitions:',regenerate(args.paper))
    else:
        if not args.results or not args.out or not args.protocol:
            parser.error('--results, --protocol and --out are required in rerun mode')
        from recompute_ledger import recompute
        print('Computed ledger keys:',recompute(args.results,args.specs,args.out,args.protocol,args.paper))
