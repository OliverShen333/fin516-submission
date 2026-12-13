"""Training-only diagnostics, no changes to fitted design or main model."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import json, time
import numpy as np
import pandas as pd
from scipy.linalg import qr

def condition(C):
    if not C.size:return np.nan
    w=np.linalg.eigvalsh(C)
    return float(w[-1]/w[0]) if w[0]>1e-12*w[-1] else np.inf

def diagnose(Z,names,full,groups,month,h,scale,out):
    t=time.perf_counter();d=out/'diagnostics';d.mkdir(parents=True, exist_ok=True)
    ns=[n for c in full for n in (c,'miss_'+c) if n in names]
    assert not any('tage' in n or 'tzero' in n for n in ns)
    X=Z[:,[names.index(n) for n in ns]]
    sd=X.std(0);active=np.flatnonzero(sd>1e-12);constant=[ns[i] for i in range(len(ns)) if i not in active]
    A=(X[:,active]-X[:,active].mean(0))/sd[active]
    C=A.T@A/len(A);C=(C+C.T)/2
    complete=np.full((len(ns),len(ns)),np.nan);complete[np.ix_(active,active)]=C
    keep=[];duplicates=[]
    for i in range(len(active)):
        dup=None
        for j in keep:
            # Correlation near machine precision, verified by equality of standardized columns.
            if abs(abs(C[i,j])-1)<1e-12:
                sign=1 if C[i,j]>0 else -1
                if np.max(np.abs(A[:,i]-sign*A[:,j]))<1e-10:
                    dup=(j,sign);break
        if dup is None:keep.append(i)
        else:duplicates.append({'removed':ns[active[i]],'retained':ns[active[dup[0]]],'sign':dup[1],'correlation':float(C[i,dup[0]])})
    R=C[np.ix_(keep,keep)];B=A[:,keep];bn=[ns[active[i]] for i in keep]
    w,V=np.linalg.eigh(R);null=w<=1e-12*w[-1]
    vif=np.full(len(ns),np.nan);deps=[];checks=[]
    if null.any():
        dependent=np.sum(V[:,null]**2,axis=1)>1e-10
        # Regress exactly as VIF definition; no pseudo-inverse diagonal is used.
        vals=[]
        for j in range(len(bn)):
            if dependent[j]:vals.append(np.inf)
            else:
                other=np.arange(len(bn))!=j
                residual=B[:,j]-B[:,other]@np.linalg.lstsq(B[:,other],B[:,j],rcond=None)[0]
                vals.append(float(np.sum(B[:,j]**2)/np.sum(residual**2)))
        for k in np.flatnonzero(null):
            weights=V[:,k];ix=np.flatnonzero(np.abs(weights)>1e-8)
            deps.append({'columns':'|'.join(bn[j] for j in ix),'coefficients':json.dumps({bn[j]:float(weights[j]) for j in ix}),'max_abs_residual':float(np.max(np.abs(B@weights)))})
    else:vals=np.diag(np.linalg.inv(R))
    for i,v in zip(keep,vals):vif[active[i]]=v
    # Three preselected windows, both horizons and scales, independent raw-design lstsq.
    if month in ['2021-01','2023-06','2025-12']:
        for j in range(len(bn)):
            other=np.arange(len(bn))!=j
            design=np.column_stack([np.ones(len(B)),B[:,other]])
            residual=B[:,j]-design@np.linalg.lstsq(design,B[:,j],rcond=None)[0]
            rr=float(np.sum(residual**2)/np.sum((B[:,j]-B[:,j].mean())**2))
            vi=np.inf if rr<1e-12 else 1/rr
            invval=float(vals[j]);err=abs(vi-invval) if np.isfinite(vi) and np.isfinite(invval) else (0. if np.isinf(vi) and np.isinf(invval) else np.inf)
            checks.append({'feature':bn[j],'lstsq_vif':vi,'inverse_vif':invval,'abs_error':err,'pass':bool(err<1e-6)})
    mapping={g:[n for c in cols for n in (c,'miss_'+c) if n in ns] for g,cols in groups.items()}
    assert sum(map(len,mapping.values()))==len(ns)==len(set(sum(mapping.values(),[])))
    prefix=d/f'{month}_h{h}_{scale}'
    np.savez_compressed(str(prefix)+'.npz',names=np.array(ns),corr=complete,vif=vif)
    metadata={'month':month,'h':h,'scale':scale,'n_train':len(Z),'n_columns':len(ns),'groups':mapping,'drop_assertions':{g:sorted(set(ns)-set(cols)) for g,cols in mapping.items()},'constants':constant,'duplicates':duplicates,'dependencies':deps,'checks':checks,'condition_before':np.inf if constant else condition(C),'condition_without_constants':condition(C),'condition_after':condition(R),'n_retained':len(keep),'wall_s':time.perf_counter()-t}
    for g,cols in mapping.items():assert not(set(cols)&set(metadata['drop_assertions'][g]))
    prefix.with_suffix('.json').write_text(json.dumps(metadata,indent=1))
