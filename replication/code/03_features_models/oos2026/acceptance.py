"""Independent event alignment and 1e-9 reconciliation; never waive failures."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import analytic as _parity
from safety import BASE,ROOT,RESULT,parser,authorize,audit
import json
import numpy as np
import pandas as pd

def compare(a,b,label,cols=None):
    keys=['event_id']+(['h'] if 'h' in a else [])
    j=a.merge(b,on=keys,suffixes=('_new','_ref'),validate='one_to_one')
    if len(j)!=len(a) or len(j)!=len(b):
        return [dict(check=label,column='row_count',n=len(a),reference_n=len(b),max_abs_error=np.inf,passed=False)]
    out=[]
    for col in cols or [c for c in a if c not in keys and c in b]:
        x=j[col+'_new'];y=j[col+'_ref']
        if pd.api.types.is_numeric_dtype(x):
            xx=x.to_numpy(dtype=float);yy=y.to_numpy(dtype=float);fin=np.isfinite(xx)&np.isfinite(yy)
            err=float(np.max(abs(xx[fin]-yy[fin]),initial=0))
            passed=_parity.matches(x,y,column=col)
        else:err=0.;passed=(x.fillna('').astype(str).to_numpy()==y.fillna('').astype(str).to_numpy()).all()
        out.append(dict(check=label,column=col,n=len(j),max_abs_error=err,passed=bool(passed)))
    return out

def run(args):
    global RESULT
    RESULT=args.result
    rows=[]
    for month in args.months:
        for h in [1,5]:
            a=pd.read_parquet(args.output/'A/signal'/f'{month}_h{h}.parquet')
            tp=ROOT/'wf_v21_final23/tasks'/f'{month}_h{h}_trees.parquet';mp=ROOT/'wf_v21_final23/tasks'/f'{month}_h{h}_mlp.parquet'
            audit(args.output,f'accept_{month}_h{h}',args.sample,[month],[tp,mp])
            b=pd.read_parquet(tp);m=pd.read_parquet(mp).rename(columns=lambda c:c.replace('__mlp','__frozen__N23'))
            b=b.merge(m,on='event_id',validate='one_to_one')
            rows+=compare(a,b,f'signal_{month}_h{h}')
        a=pd.read_parquet(args.output/'A/monthly'/f'{month}.parquet')
        p=ROOT/'wf_v24_delay23/monthly'/f'{month}.parquet'
        audit(args.output,f'accept_delay_{month}',args.sample,[month],[p])
        rows+=compare(a,pd.read_parquet(p),f'delay_{month}')
    if len(args.months)>1 and args.months[0].endswith('-01'):
        first=args.months[0]
        for h in [1,5]:
            pa=args.output/'A/signal'/f'{first}_h{h}.parquet';pb=args.output/'B/signal'/f'{first}_h{h}.parquet'
            audit(args.output,f'B_first_month_{h}',args.sample,[first],[pa,pb])
            rows+=compare(pd.read_parquet(pa),pd.read_parquet(pb),f'B_equals_A_first_month_h{h}')
        pa=args.output/'A/monthly'/f'{first}.parquet';pb=args.output/'B/monthly'/f'{first}.parquet'
        audit(args.output,'B_first_delay',args.sample,[first],[pa,pb])
        rows+=compare(pd.read_parquet(pa),pd.read_parquet(pb),'B_equals_A_first_month_delay')
    d=pd.DataFrame(rows);path=RESULT/'tables'/('prediction_reconciliation_'+args.months[0]+'_'+args.months[-1]+'.csv');d.to_csv(path,index=False)
    print('PREDICTION_RECONCILIATION',len(d),'checks; failed',int((~d.passed).sum()),'max_abs_error',d.max_abs_error.max(),flush=True)
    if not d.passed.all():raise AssertionError(d[~d.passed].to_dict('records'))

if __name__=='__main__':run(authorize(parser(__doc__).parse_args()))
