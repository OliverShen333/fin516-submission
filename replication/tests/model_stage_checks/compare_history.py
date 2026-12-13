"""Acceptance-only historical prediction, selection and path comparison."""
import argparse
import json
import pickle
from pathlib import Path
import numpy as np
import pandas as pd


def recursive(a,b,path,rows):
    if isinstance(a,dict):
        assert set(a)==set(b),(path,set(a)^set(b))
        for k in a:recursive(a[k],b[k],path+'/'+str(k),rows)
    elif isinstance(a,(list,tuple)):
        assert len(a)==len(b),path
        for i,(x,y) in enumerate(zip(a,b)):recursive(x,y,path+'/'+str(i),rows)
    elif isinstance(a,np.ndarray):
        assert a.shape==b.shape,path
        if np.issubdtype(a.dtype,np.number):
            passed=np.allclose(a,b,atol=1e-9,rtol=1e-8,equal_nan=True)
            error=float(np.nanmax(np.abs(a.astype(float)-b.astype(float)),initial=0))
        else:passed=np.array_equal(a,b);error=0
        rows.append(dict(field=path,passed=bool(passed),max_abs=error))
    elif isinstance(a,(float,np.floating)):
        rows.append(dict(field=path,passed=bool(np.isclose(a,b,atol=1e-9,rtol=1e-8,equal_nan=True)),max_abs=float(abs(a-b))))
    else:assert a==b,(path,a,b)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--generated-data',required=True,type=Path)
    p.add_argument('--generated-results',required=True,type=Path)
    p.add_argument('--reference-data',required=True,type=Path)
    p.add_argument('--reference-results',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--include-h13',action='store_true')
    args=p.parse_args();rows=[]
    selection='2026-12-03_models_pruning/features_pruned.json'
    a=json.loads((args.generated_results/selection).read_text())
    b=json.loads((args.reference_results/selection).read_text())
    for field in ('features','months','train_months','validation_months','retained_groups_union','rule_A'):
        recursive(a[field],b[field],'selection/'+field,rows)
    for name in ('sel2020.pkl','win00.pkl'):
        path=Path('wf_v16_lasso/sel')/name
        a=pickle.loads((args.generated_data/path).read_bytes())
        b=pickle.loads((args.reference_data/path).read_bytes())
        recursive(a,b,'lasso/'+name,rows)
    if args.include_h13:
        for h in (1,5):
            relative=Path('wf_v13_main/tasks')/f'2021-01_h{h}.parquet'
            a=pd.read_parquet(args.generated_data/relative);b=pd.read_parquet(args.reference_data/relative)
            assert list(a.columns)==list(b.columns)
            assert a.event_id.to_list()==b.event_id.to_list()
            for column in a:
                if pd.api.types.is_numeric_dtype(a[column]):
                    x=a[column].to_numpy();y=b[column].to_numpy()
                    exact=pd.api.types.is_integer_dtype(a[column]) or any('__'+m in column for m in ('M6','M7','H6','H7'))
                    passed=np.array_equal(x,y,equal_nan=True) if exact else np.allclose(x,y,atol=1e-9,rtol=1e-8,equal_nan=True)
                    rows.append(dict(field=f'H13/h{h}/{column}',kind='tree_or_integer_exact' if exact else 'analytic',passed=bool(passed),max_abs=float(np.max(abs(x.astype(float)-y.astype(float))))))
                else:assert a[column].equals(b[column]),column
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(rows,indent=2)+'\n')
    failures=[r for r in rows if not r['passed']]
    print(json.dumps(dict(checks=len(rows),failures=failures),indent=2))
    if failures:raise SystemExit(1)


if __name__=='__main__':main()
