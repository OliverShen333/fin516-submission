"""Compare explicit development references, never used by production adapters."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd


def compare(a,b,label,ignore=(),exact_floats=False):
    assert list(a.columns)==list(b.columns),(label,'column mismatch')
    assert len(a)==len(b),(label,len(a),len(b))
    rows=[]
    for c in a:
        if c in ignore:continue
        if pd.api.types.is_numeric_dtype(a[c]) and pd.api.types.is_numeric_dtype(b[c]):
            exact=pd.api.types.is_integer_dtype(a[c]) or pd.api.types.is_bool_dtype(a[c])
            ok=np.array_equal(a[c],b[c],equal_nan=True) if exact or exact_floats else np.allclose(a[c],b[c],atol=1e-9,rtol=1e-8,equal_nan=True)
            delta=np.abs(a[c].to_numpy(float)-b[c].to_numpy(float))
            err=float(np.nanmax(delta)) if np.isfinite(delta).any() else 0.
        else:
            ok=a[c].fillna('<NULL>').astype(str).equals(b[c].fillna('<NULL>').astype(str));err=0.
        rows.append(dict(file=label,column=c,n=len(a),passed=bool(ok),max_abs_error=err))
    return rows


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--actual',type=Path,required=True)
    p.add_argument('--reference',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--ignore-column',action='append',default=[],help='Explicit presentation-only column exclusions, recorded in stdout')
    p.add_argument('--exact-floats',action='store_true',help='Require identical numeric arrays for locked repeats')
    args=p.parse_args();rows=[]
    if args.actual.is_dir():
        for name in ['gross_net_grid','gross_net_by_segment','gross_net_by_year','gross_net_applicable_windows','any_positive_net']:
            rows+=compare(pd.read_csv(args.actual/(name+'.csv')),pd.read_csv(args.reference/(name+'.csv')),name,args.ignore_column,args.exact_floats)
    else:
        rows+=compare(pd.read_parquet(args.actual),pd.read_parquet(args.reference),args.actual.name,args.ignore_column,args.exact_floats)
    pd.DataFrame(rows).to_csv(args.out,index=False)
    print(json.dumps(dict(checks=len(rows),failed=sum(not r['passed'] for r in rows),max_abs_error=max(r['max_abs_error'] for r in rows),ignored_columns=args.ignore_column)))
    assert all(r['passed'] for r in rows)


if __name__=='__main__':main()
