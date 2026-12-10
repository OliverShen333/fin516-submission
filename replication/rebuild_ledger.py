"""Regenerate shipped numeric macro definitions from the ledger.

Historical unreferenced aliases remain frozen. Formatter functions are copied
from the published p48 generator; the register is never re-estimated here.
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
    print('Identical regenerated macro definitions:', regenerate(Path(sys.argv[1])))
