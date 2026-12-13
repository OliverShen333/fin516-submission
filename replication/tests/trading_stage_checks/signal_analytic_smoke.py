"""Diagnostic O23/T23 signal window when the historical torch build is absent.

This extracts the production signal body and omits only the N23 block. It writes
under a diagnostic directory, never production signal paths or stage receipts.
It is not acceptance of N23 or the full O stage.
"""
import ast
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

PACKAGE=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(PACKAGE/'code/03_features_models/oos2026'))
import fit
from safety import ROOT, BASE, authorize, parser, previous


def main():
    if not os.environ.get('SLURM_JOB_ID'):raise RuntimeError('Slurm required')
    p=parser(__doc__);p.set_defaults(sample='oos2026',months='2026-01')
    args=authorize(p.parse_args())
    diagnostic=args.output/'diagnostic_analytic'
    diagnostic.mkdir(parents=True,exist_ok=True)
    if not (diagnostic/'lags').exists():
        (diagnostic/'lags').symlink_to(args.output/'lags',target_is_directory=True)
    args.output=diagnostic;args.protocol='A'
    tree=ast.parse(Path(fit.__file__).read_text())
    function=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='train')
    class AnalyticOnly(ast.NodeTransformer):
        def visit_Assign(self,node):
            if any(isinstance(t,ast.Name) and t.id=='arch' for t in node.targets):return None
            return node
        def visit_For(self,node):
            self.generic_visit(node)
            # The scale loop has one Y=np.column_stack assignment introducing
            # the complete neural block, after the unmodified OLS/tree block.
            for i,n in enumerate(node.body):
                if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='Y' for t in n.targets):
                    node.body=node.body[:i]
                    break
            return node
    function=AnalyticOnly().visit(function)
    ns=dict(fit.__dict__)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[function],type_ignores=[])),'diagnostic_signal_analytic','exec'),ns)
    c,t,_=fit.dependencies(include_mlp=False)
    for month in args.months:ns['train'](c,t,None,args,previous(month),[month],month)
    import pandas as pd
    import numpy as np
    reference=Path(os.environ['FIN516_SMOKE_REFERENCE'])
    rows=[]
    for month in args.months:
        for h in [1,5]:
            a=pd.read_parquet(args.output/'A/signal'/f'{month}_h{h}.parquet')
            b=pd.read_parquet(reference/'A/signal'/f'{month}_h{h}.parquet')
            assert a.event_id.equals(b.event_id)
            for column in a:
                if pd.api.types.is_numeric_dtype(a[column]):
                    passed=np.allclose(a[column],b[column],atol=1e-9,rtol=1e-8,equal_nan=True)
                    delta=np.abs(a[column].to_numpy(float)-b[column].to_numpy(float));err=float(np.nanmax(delta))
                else:passed=a[column].equals(b[column]);err=0.
                rows.append(dict(month=month,h=h,column=column,n=len(a),passed=bool(passed),max_abs_error=err))
    pd.DataFrame(rows).to_csv(diagnostic/'comparison.csv',index=False)
    print(json.dumps(dict(checks=len(rows),failed=sum(not r['passed'] for r in rows),models=['O23','T23'],diagnostic_only=True)))
    assert all(r['passed'] for r in rows)


if __name__=='__main__':main()
