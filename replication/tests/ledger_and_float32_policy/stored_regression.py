"""Independent delivered-value and macro regression using explicit result inputs.

The results root must include all registered producer outputs. Shipped stored_results
alone intentionally fails because four historical inputs and funding are absent there.
This is a regression oracle, never part of the raw production path.
"""
from pathlib import Path
import argparse
import csv
import json
import re
import sys

PACKAGE=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(PACKAGE))
from recompute_ledger import Computer,format_value,used_keys


def check(results,protocol,out):
    doc=json.loads((PACKAGE/'ledger_specs.json').read_text())
    computer=Computer(results,doc['entries'],protocol)
    reference={r['id']:r for r in csv.DictReader((PACKAGE/'paper/ledger/ledger.csv').open())}
    records=[]
    for spec in doc['entries']:
        rid=spec['id'];values=computer.compute(rid)
        if rid not in reference:continue
        for field in ('value','ci_lo','ci_hi'):
            a,b=reference[rid][field],str(values[field])
            try:passed=float(a)==float(b)
            except ValueError:passed=a==b
            records.append(dict(id=rid,field=field,reference=a,new=b,pass_exact=passed))
    macros=[];removed=[]
    for filename,layout in doc['macro_files'].items():
        path=PACKAGE/'paper/ledger'/filename
        if filename=='ledger_ci_macros.tex':path=PACKAGE/'paper'/filename
        old={m[1]:m[2] for m in re.finditer(r'\\expandafter\\gdef\\csname ([^ ]+)\\endcsname\{(.*)\}\n',path.read_text())}
        names=set()
        for item in layout:
            if isinstance(item,str):continue
            rid=item['id'];values=computer.compute(rid);rule=item.get('format',computer.specs[rid]['format'])
            name=re.search(r'\\csname ([^ ]+)\\endcsname',item['prefix'])[1];names.add(name)
            body=('['+format_value(values['ci_lo'],rule)+', '+format_value(values['ci_hi'],rule)+']' if item.get('ci') else format_value(values['value'],rule))
            if name in old:macros.append(dict(file=filename,key=name,reference=old[name],new=body,pass_exact=old[name]==body))
        removed.extend(dict(file=filename,key=name) for name in sorted(old.keys()-names))
    missing=sorted(used_keys(PACKAGE/'paper')-computer.specs.keys())
    summary=dict(keys=len(computer.specs),registered=len(reference),value_failures=sum(not r['pass_exact'] for r in records),
                 macro_failures=sum(not r['pass_exact'] for r in macros),macro_definitions=len(macros),missing_active=missing,
                 removed_unbound_aliases=len(removed))
    Path(out).write_text(json.dumps(dict(summary=summary,values=records,macros=macros,removed=removed),indent=2)+'\n')
    print(json.dumps(summary));return bool(summary['value_failures'] or summary['macro_failures'] or missing)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ['results','protocol','out']:parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args();raise SystemExit(check(args.results,args.protocol,args.out))
