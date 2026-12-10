"""T7: reuse final23_diag's OLS shared and unique contribution definitions."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
from safety import BASE,ROOT,RESULT,parser,authorize,audit
import importlib.util
import numpy as np
import pandas as pd

KEY=['q','drv_perp','drv_spot','s1_1s','p1_1s','spot_push','perp_push','log_D']

def run(args):
    global RESULT
    RESULT=args.result
    spec=importlib.util.spec_from_file_location('frozen_ols_engine',BASE/'code/final23_diag/engine.py')
    engine=importlib.util.module_from_spec(spec)
    import sys
    sys.modules[spec.name]=engine;spec.loader.exec_module(engine)
    rows=[];signs=[];missing=[];checks=[]
    for month in args.months:
        for h in [1,5]:
            for scale in ['norm','bps']:
                p=args.output/'A/diagnostics'/f'{month}_h{h}_{scale}_gram.npz'
                audit(args.output,f'diagnostics_{month}_{h}_{scale}',args.sample,[month],[p])
                if not p.exists():
                    from fit import dependencies,load
                    from safety import previous
                    c,_,_=dependencies();months=previous(month)
                    e=load(c,args,months+[month],f'gram_{month}_{h}_{scale}');tr=c.trainmask(e,months)
                    X=c.build(e,scale=='norm',1);pr=c.Prep().fit(X,tr);A=pr.transform(X,tr)
                    Y=np.column_stack([c.clipy(c.targets(e,h)[f'Y_{leg}_{scale}'][tr]) for leg in ['cs','cp']])
                    p.parent.mkdir(parents=True,exist_ok=True)
                    np.savez_compressed(p,G=A.T@A,B=A.T@Y,C=np.sum(Y*Y,axis=0),owners=np.asarray(pr.owners),features=np.asarray(c.FULL))
                z=np.load(p);G=z['G'];B=z['B'];C=z['C'];owners=z['owners'].tolist();features=z['features'].tolist()
                r2,u,red,beta=engine.metrics(G,B,C,owners,features)
                H,b,t=engine.centered(G,B,C);groups=np.array([features.index(o) for o in owners[1:]])
                draws=engine.sample(H,b,t,groups,engine.permutations(len(features),20000))
                phi=draws.mean(0);se=draws.std(0,ddof=1)/np.sqrt(len(draws))
                for k,leg in enumerate(['cs','cp']):
                    error=abs(phi[:,k].sum()-r2[k]);checks.append(dict(month=month,h=h,scale=scale,leg=leg,max_abs_error=error,passed=bool(error<1e-8 and np.min(u[:,k])>-1e-9)))
                for j,feature in enumerate(features):
                    if feature not in KEY:continue
                    idx=owners[1:].index(feature)
                    for k,leg in enumerate(['cs','cp']):rows.append(dict(month=month,h=h,scale=scale,leg=leg,feature=feature,beta=beta[idx,k],phi=phi[j,k],phi_se=se[j,k],u=u[j,k],r2=r2[k],permutations=20000))
    data=pd.DataFrame(rows)
    if len(data):
        for key,g in data.groupby(['h','scale','leg','feature']):
            v=np.sign(g.beta.to_numpy());signs.append(dict(zip(['h','scale','leg','feature'],key),n=len(v),positive_share=float((v>0).mean()),negative_share=float((v<0).mean()),sign_consistency=float(max((v>0).mean(),(v<0).mean()))))
    data.to_csv(RESULT/'tables/feature_window_contributions.csv',index=False)
    pd.DataFrame(checks).to_csv(RESULT/'tables/feature_numerical_checks.csv',index=False)
    assert all(r['passed'] for r in checks)
    pd.DataFrame(signs).to_csv(RESULT/'tables/feature_sign_consistency.csv',index=False)
    # Development comparison comes from already frozen 60-window coefficients.
    if args.sample=='oos2026':
        import references
        references.verify();candidates=[references.REFERENCE/'development_coefficients.csv']
    else:candidates=list((BASE/'results/2026-12-05_final23_diag/tables').glob('*coef*.csv'))
    refs=[]
    for p in candidates:
        d=pd.read_csv(p)
        if 'beta' in d and ('owner' in d or 'feature' in d):
            col='owner' if 'owner' in d else 'feature';d=d[d[col].isin(KEY)]
            d['source']=str(p);refs.append(d)
    if refs:
        dev=pd.concat(refs,ignore_index=True);dev.to_csv(RESULT/'tables/development_feature_coefficients.csv',index=False)
        if {'owner','target','scale','h','term'}<=set(dev):
            dev=dev[dev.term==dev.owner].copy();dev['leg']=dev.target.str.split('_').str[1]
            dd=[]
            for key,g in dev.groupby(['h','scale','leg','owner']):
                v=np.sign(g.beta.to_numpy());dd.append(dict(zip(['h','scale','leg','feature'],key),development_windows=len(v),development_sign_consistency=float(max((v>0).mean(),(v<0).mean()))))
            pd.DataFrame(signs).merge(pd.DataFrame(dd),on=['h','scale','leg','feature'],how='left').to_csv(RESULT/'tables/feature_sign_development_comparison.csv',index=False)
    if missing:raise FileNotFoundError('Missing training statistics: '+str(missing))
    print('DIAGNOSTICS',len(data),'feature cells',flush=True)

if __name__=='__main__':run(authorize(parser(__doc__).parse_args()))
