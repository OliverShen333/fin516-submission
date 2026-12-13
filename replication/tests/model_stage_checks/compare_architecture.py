"""Acceptance-only exact comparison of freshly selected architecture metadata."""
import argparse
import json
from pathlib import Path


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--final-results',type=Path,required=True)
    p.add_argument('--legacy-results',type=Path,required=True)
    p.add_argument('--reference-results',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args();rows=[]
    for name,root in (('2026-12-05_final23_models',args.final_results),
                      ('2026-12-04_mlp',args.legacy_results)):
        relative=Path(name)/'architecture_frozen.json'
        a=json.loads((root/relative).read_text());b=json.loads((args.reference_results/relative).read_text())
        rows.append(dict(stage=name,passed=a==b,generated=a,reference=b))
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(rows,indent=2)+'\n')
    print(json.dumps(rows,indent=2))
    assert all(r['passed'] for r in rows),'architecture or metadata schema changed'
