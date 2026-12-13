"""Strict acceptance-only monthly table comparison, including seeded intervals."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--generated-data',type=Path,required=True)
    p.add_argument('--reference-results',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args();rows=[]
    for root,reference in (
        ('wf_v13_main','2026-12-03_models_pruning/tables/monthly_metrics.csv'),
        ('wf_v17_mlp','2026-12-04_mlp/tables/monthly_metrics_mlp.csv'),
        ('wf_v21_final23','2026-12-05_final23_models/tables/monthly_metrics.csv')):
        a=pd.read_csv(args.generated_data/root/'eval/month_2021-01.csv')
        b=pd.read_csv(args.reference_results/reference);b=b[b.month=='2021-01']
        keys=['horizon','period','month','driver','role','scale','model']+(['scheme'] if 'scheme' in a else [])
        assert set(a.columns)==set(b.columns),(root,set(a)^set(b))
        a=a.set_index(keys).sort_index();b=b.set_index(keys).sort_index()
        assert a.index.is_unique and b.index.is_unique and a.index.equals(b.index),root
        for c in a:
            if pd.api.types.is_numeric_dtype(a[c]):
                x=a[c].to_numpy();y=b[c].to_numpy()
                exact=pd.api.types.is_integer_dtype(a[c]) or pd.api.types.is_bool_dtype(a[c])
                same=np.array_equal(x,y,equal_nan=True) if exact else np.allclose(x,y,atol=1e-9,rtol=1e-8,equal_nan=True)
                error=abs(x.astype(float)-y.astype(float));finite=np.isfinite(error)
                rows.append(dict(stage=root,field=c,n=len(a),kind='exact' if exact else 'strict_analytic',
                                 max_abs=float(error[finite].max(initial=0)),passed=bool(same)))
            else:
                assert a[c].equals(b[c]),(root,c)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(rows,indent=2)+'\n')
    failures=[r for r in rows if not r['passed']]
    print(json.dumps(dict(checks=len(rows),failures=failures),indent=2))
    if failures:raise SystemExit(1)


if __name__=='__main__':main()
