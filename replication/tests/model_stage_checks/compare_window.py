"""Compare generated window predictions, keeping NN metrics distinct from arrays.

This is an acceptance-only command; reference roots are never model inputs.
NN repeat arrays must be exact; cross-build NN IC/R2 use registered tolerances.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd


def metrics(y, x):
    return {'ic':float(np.corrcoef(y,x)[0,1]),
            'r2':float(1-np.sum((y-x)**2)/np.sum((y-y.mean())**2))}


def compare(generated, reference, month, repeat=None, repeat_prefix=''):
    rows=[]
    for h in (1,5):
        a=pd.read_parquet(generated/'tasks'/f'{month}_h{h}_trees.parquet')
        b=pd.read_parquet(reference/'tasks'/f'{month}_h{h}_trees.parquet')
        assert a.event_id.is_unique and b.event_id.is_unique
        assert a.event_id.to_list()==b.event_id.to_list()
        assert list(a.columns)==list(b.columns)
        for c in a:
            if not pd.api.types.is_numeric_dtype(a[c]):
                assert a[c].equals(b[c]),c
                continue
            x=a[c].to_numpy();y=b[c].to_numpy()
            # Every tree variant is exact, including selected-grid controls.
            exact='__frozen__T23' in c or pd.api.types.is_integer_dtype(a[c])
            passed=np.array_equal(x,y,equal_nan=True) if exact else np.allclose(x,y,atol=1e-9,rtol=1e-8,equal_nan=True)
            rows.append(dict(h=h,field=c,kind='tree_exact' if exact else 'analytic',
                             max_abs=float(np.max(np.abs(x.astype(float)-y.astype(float)))),passed=bool(passed)))
        n=pd.read_parquet(generated/'tasks'/f'{month}_h{h}_mlp.parquet')
        old=pd.read_parquet(reference/'tasks'/f'{month}_h{h}_mlp.parquet')
        assert n.event_id.to_list()==a.event_id.to_list()==old.event_id.to_list()
        if repeat:
            repeated=pd.read_parquet(repeat/'tasks'/f'{repeat_prefix}{month}_h{h}_mlp.parquet')
            assert n.event_id.to_list()==repeated.event_id.to_list()
        for c in n:
            if not c.endswith('__mlp'):continue
            if repeat:
                rows.append(dict(h=h,field=c,kind='nn_repeat_exact',
                                 passed=bool(np.array_equal(n[c].to_numpy(),repeated[c].to_numpy()))))
            actual=a[c.removesuffix('__mlp')+'_actual'].to_numpy()
            newmet=metrics(actual,n[c].to_numpy());oldmet=metrics(actual,old[c].to_numpy())
            for name,value in newmet.items():
                rows.append(dict(h=h,field=c,kind='nn_'+name,new=value,reference=oldmet[name],
                                 abs_error=abs(value-oldmet[name]),passed=bool(np.isclose(value,oldmet[name],atol=.001,rtol=.005))))
            rows.append(dict(h=h,field=c,kind='nn_array_information_only',
                             max_abs=float(np.max(abs(n[c].to_numpy()-old[c].to_numpy()))),passed=True))
        # Paper samples combine physical legs by driver and leading/following role.
        spot=a.driver.to_numpy()=='spot_dominant'
        for driver in ('combined','spot_dominant','perp_dominant'):
            mask=a.driver.isin(['spot_dominant','perp_dominant']).to_numpy() if driver=='combined' else a.driver.to_numpy()==driver
            for role in ('leading','following'):
                cs=spot if role=='leading' else ~spot
                for scale in ('norm','bps'):
                    actual=np.where(cs,a[f'Y_cs_{scale}_actual'],a[f'Y_cp_{scale}_actual'])[mask]
                    predicted=np.where(cs,n[f'Y_cs_{scale}__mlp'],n[f'Y_cp_{scale}__mlp'])[mask]
                    reference_pred=np.where(cs,old[f'Y_cs_{scale}__mlp'],old[f'Y_cp_{scale}__mlp'])[mask]
                    newmet=metrics(actual,predicted);oldmet=metrics(actual,reference_pred)
                    for metric,value in newmet.items():
                        rows.append(dict(h=h,kind='nn_sample_'+metric,driver=driver,role=role,scale=scale,
                                         n=len(actual),new=value,reference=oldmet[metric],abs_error=abs(value-oldmet[metric]),
                                         passed=bool(np.isclose(value,oldmet[metric],atol=.001,rtol=.005))))
    # A metric tolerance cannot excuse changed architecture or stopping epochs.
    for family in ('wf_v21_final23','wf_v17_mlp'):
        newroot=generated if family=='wf_v21_final23' else generated.parent/family
        oldroot=reference if family=='wf_v21_final23' else reference.parent/family
        newlogs=json.loads((newroot/'checks'/f'{month}_log.json').read_text())
        oldlogs=json.loads((oldroot/'checks'/f'{month}_log.json').read_text())
        key=lambda r:(r['h'],r['scale'],r['loss'])
        oldby={key(r):r for r in oldlogs}
        assert {key(r) for r in newlogs}==set(oldby)
        for record in newlogs:
            previous=oldby[key(record)]
            for field in ('hidden','dropout','weight_decay','failed','nonfinite','constant'):
                rows.append(dict(kind='nn_training_protocol',family=family,h=record['h'],scale=record['scale'],
                                 loss=record['loss'],field=field,passed=record[field]==previous[field]))
            assert len(record['seeds'])==len(previous['seeds'])==5
            for seed,oldseed in zip(record['seeds'],previous['seeds']):
                fields=set(seed)-{'stage1_best_val'}
                assert fields==set(oldseed)-{'stage1_best_val'}
                for field in fields:
                    rows.append(dict(kind='nn_stopping_protocol',family=family,h=record['h'],scale=record['scale'],
                                     loss=record['loss'],seed=seed['seed'],field=field,passed=seed[field]==oldseed[field]))
        if repeat and family=='wf_v21_final23':
            repeated=json.loads((repeat/'checks'/f'{repeat_prefix}{month}_log.json').read_text())
            for a,b in zip(newlogs,repeated):
                rows.append(dict(kind='nn_repeat_training_exact',h=a['h'],scale=a['scale'],loss=a['loss'],
                                 passed=a['seeds']==b['seeds']))
    return rows


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--generated',type=Path,required=True)
    p.add_argument('--reference',type=Path,required=True)
    p.add_argument('--repeat',type=Path)
    p.add_argument('--repeat-prefix',default='')
    p.add_argument('--month',default='2021-01')
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    rows=compare(args.generated,args.reference,args.month,args.repeat,args.repeat_prefix)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(rows,indent=2)+'\n')
    failures=[r for r in rows if not r['passed']]
    print(json.dumps(dict(checks=len(rows),failures=failures),indent=2))
    if failures:raise SystemExit(1)
