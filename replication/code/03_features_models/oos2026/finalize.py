"""Collect newly computed validation tables and audited input paths."""
import hashlib
import json
from pathlib import Path
import pandas as pd
from safety import BASE, ROOT, parser, authorize, validate


def run(args):
    rows = []
    for p in sorted((args.result/'tables').glob('*.csv')):
        try:
            d = pd.read_csv(p)
        except pd.errors.EmptyDataError:
            continue
        if 'passed' in d:
            passed = d.passed.astype(str).str.lower().isin(['true','1'])
            rows.append(dict(file=p.name, checks=len(d), failed=int((~passed).sum()), passed=bool(passed.all())))
    audit = []
    for p in sorted(args.output.glob('inputs/*.json')):
        d = json.loads(p.read_text())
        validate(d['sample'], d['months'])
        if d['sample'] != args.sample:
            continue
        audit.append(dict(manifest=str(p),sample=d['sample'],months=','.join(d['months']),max_month=max(d['months']),paths=';'.join(d['paths'])))
    pd.DataFrame(audit).to_csv(args.result/'tables/input_manifest.csv',index=False)
    pd.DataFrame(rows).to_csv(args.result/'tables/acceptance_summary.csv',index=False)
    source = []
    for directory in ['oos2026','final23_models','delay23']:
        for p in sorted((BASE/'code'/directory).glob('*.py')):
            source.append(dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
    pd.DataFrame(source).to_csv(args.result/'tables/code_provenance.csv',index=False)
    if any(not r['passed'] for r in rows):
        raise ValueError('Numerical acceptance checks failed; see acceptance_summary.csv')


if __name__ == '__main__':
    run(authorize(parser(__doc__).parse_args()))
