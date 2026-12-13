"""Bind every physical ledger input to one registered numerical stage owner."""
import argparse
import json
from pathlib import Path

P=Path(__file__).resolve().parents[1]


def audit():
    graph=json.loads((P/'pipeline/stages.json').read_text())['stages']
    specs=json.loads((P/'ledger_specs.json').read_text())['entries']
    bindings={}
    def visit(value,key):
        if isinstance(value,dict):
            source=value.get('source')
            if isinstance(source,str) and source!='protocol.json' and source.endswith(('.csv','.csv.gz','.json')) and not source.startswith('(derived)'):
                bindings.setdefault(source,set()).add(key)
            for child in value.values():visit(child,key)
        elif isinstance(value,list):
            for child in value:visit(child,key)
    for spec in specs:visit(spec,spec['id'])
    rows=[]
    for source,keys in sorted(bindings.items()):
        owners=[]
        for name,stage in graph.items():
            prefixes=[p.removeprefix('results/') for p in stage['parents'] if p.startswith('results/')]
            if any(source==p or source.startswith(p+'/') for p in prefixes):owners.append(name)
        if len(owners)!=1:raise ValueError(f'Ledger input needs exactly one owner: {source}: {owners}')
        stage=owners[0]
        rows.append(dict(source=source,stage=stage,owner=graph[stage]['owner'],ledger_keys=sorted(keys)))
    return dict(schema_version=1,inputs=rows,input_files=len(rows),registered_keys=len(specs))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    result=audit()
    if args.output:args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(f"PASS: {result['input_files']} physical result inputs have unique stage owners")
