# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import sys
sys.path.insert(0,_fin_config.resolve('repo', 'code/oos2026'))
"""Parameter-only reuse of frozen final23/delay23 primitives; A and B."""
import os
import sys
from pathlib import Path
from safety import BASE, ROOT, parser, authorize, previous, audit, validate, months_between

def dependencies():
    sys.path.insert(0,str(BASE/'code/final23_models'))
    import common as c
    import fit_trees as trees
    import mlp
    return c, trees, mlp

def load(c, args, months, label):
    import pandas as pd
    import numpy as np
    validate(args.sample, months)
    paths = [ROOT/('dev' if m<'2025' else 'lockbox_'+m[:4])/(m+'.parquet') for m in months]
    lagpaths = [(ROOT/'lags_v4/K5' if m<'2026-01' else args.output/'lags/K5')/(m+'.parquet') for m in months]
    audit(args.output,label,args.sample,months,paths+lagpaths)
    e = (c.load_dev(c.RAW, months) if args.sample=='pseudo2025' else
         pd.concat([pd.read_parquet(p,columns=c.RAW) for p in paths],ignore_index=True))
    cols=['event_id']+[f'{a}{j}_h1' for a in 'sp' for j in range(1,6)]+[f'{n}_h{h}' for h in [1,5] for n in ['ys','yp','hist_ok']]
    lag=pd.concat([pd.read_parquet(p,columns=cols) for p in lagpaths],ignore_index=True)
    e=e.merge(lag,on='event_id',validate='one_to_one')
    ends=e.groupby('month').start.max().to_dict()
    cutoff=pd.Timestamp('2025-12-31 23:59:59' if args.sample=='pseudo2025' else '2026-11-30 23:59:59',tz='UTC').timestamp()
    e=e.loc[e.hist_ok_h1.to_numpy(bool)&(e.start.to_numpy()+5<=cutoff)].reset_index(drop=True)
    e.attrs['raw_month_ends']=ends
    assert e.event_id.is_unique
    assert np.isfinite(e[[f'{a}{j}_h1' for a in 'sp' for j in range(1,6)]]).all().all()
    return e

def train(c,t,m,args,trainmonths,testmonths,label):
    import numpy as np
    import pandas as pd
    import json
    e=load(c,args,trainmonths+testmonths,label)
    tr=c.trainmask(e,trainmonths); it=c.trainmask(e,trainmonths[:10]); iv=e.month.isin(trainmonths[10:]).to_numpy(); te=e.month.isin(testmonths).to_numpy()
    assert e.start[tr].max()+3600<=e.start[te].min()
    assert e.start[it].max()+3600<=e.start[iv].min()
    arch=json.loads((c.RESULT/'architecture_frozen.json').read_text())
    trial=[]; epochs=[]; coefs=[]
    for h in [1,5]:
        tg=c.targets(e,h)
        q=e.loc[te,['event_id','month','day','start','sign','driver','D']].reset_index(drop=True)
        for scale in ['norm','bps']:
            X=c.build(e,scale=='norm',1)
            prep=c.Prep().fit(X,tr); inner=c.Prep().fit(X,it)
            A=prep.transform(X,tr); B=prep.transform(X,te); C=inner.transform(X,it); V=inner.transform(X,iv)
            ai=[j for j in range(1,A.shape[1]) if A[:,j].std()>1e-12]; ci=[j for j in range(1,C.shape[1]) if C[:,j].std()>1e-12]
            dg=args.output/args.protocol/'diagnostics';dg.mkdir(parents=True,exist_ok=True)
            YY=np.column_stack([c.clipy(tg[f'Y_{leg}_{scale}'][tr]) for leg in ['cs','cp']])
            np.savez_compressed(dg/f'{label}_h{h}_{scale}_gram.npz',G=A.T@A,B=A.T@YY,C=np.sum(YY*YY,axis=0),owners=np.asarray(prep.owners),features=np.asarray(c.FULL))
            for leg in ['cs','cp']:
                name=f'Y_{leg}_{scale}'; yr=tg[name]; y=c.clipy(yr[tr]); v=c.clipy(yr[it]); mu=y.mean(); sd=y.std() or 1.; cm=v.mean(); cs=v.std() or 1.
                q[name+'_actual']=yr[te]; q[name+'_L0']=mu
                pp,beta=c.ols(A[:,[0]+ai],y,B[:,[0]+ai]); q[name+'__frozen__O23']=pp
                coefs.extend(dict(window=label,h=h,scale=scale,leg=leg,feature=prep.owners[j],beta=float(b)) for j,b in zip([0]+ai,beta))
                trials=[t.tune(C[:,ci],(v-cm)/cs,V[:,ci],(yr[iv]-cm)/cs,conf,600) for conf in t.EXP]
                r=min(trials,key=lambda z:z['loss'])
                model=t.HistGradientBoostingRegressor(**t.params((r['lr'],r['leaves'],r['depth'])),max_iter=r['best_iter'])
                model.fit(A[:,ai],(y-mu)/sd); q[name+'__frozen__T23']=model.predict(B[:,ai])*sd+mu
                trial.extend(dict(window=label,h=h,scale=scale,leg=leg,**x) for x in trials)
            Y=np.column_stack([tg['Y_cs_'+scale],tg['Y_cp_'+scale]])
            Y1,mu1,sd1=m.std_targets(Y,it); Y2,mu2,sd2=m.std_targets(Y,tr)
            ca=m.cols_for(prep,A,c.FULL); cc=m.cols_for(inner,C,c.FULL)
            Xi=m.torch.tensor(C[:,cc],dtype=m.torch.float32); Yi=m.torch.tensor((Y1-mu1)/sd1,dtype=m.torch.float32)
            Xv=m.torch.tensor(V[:,cc],dtype=m.torch.float32); Yv=m.torch.tensor((Y[iv]-mu1)/sd1,dtype=m.torch.float32)
            Xt=m.torch.tensor(A[:,ca],dtype=m.torch.float32); Yt=m.torch.tensor((Y2-mu2)/sd2,dtype=m.torch.float32); Xb=m.torch.tensor(B[:,ca],dtype=m.torch.float32)
            preds=[]; ar=arch[scale]
            for seed in m.SEEDS:
                m.MAX_EPOCHS=60
                _,info=m.train_one(Xi,Yi,Xv,Yv,ar['hidden'],ar['dropout'],ar['weight_decay'],seed,'mse')
                if h==1 and scale=='bps' and info['epochs_run']>=60:
                    m.MAX_EPOCHS=120
                    _,info=m.train_one(Xi,Yi,Xv,Yv,ar['hidden'],ar['dropout'],ar['weight_decay'],seed,'mse')
                net,_=m.train_one(Xt,Yt,None,None,ar['hidden'],ar['dropout'],ar['weight_decay'],seed,'mse',fixed_epochs=max(1,info['best_epoch']))
                # Apply the frozen network month by month, matching protocol A's
                # GEMM shape and chunk boundaries. Torch CPU float32 GEMM can
                # differ by a few ulps when several test months are concatenated.
                month_labels=e.loc[te,'month'].to_numpy()
                predictions=np.empty((len(Xb),2),dtype=np.float32)
                for tm in testmonths:
                    ix=np.flatnonzero(month_labels==tm)
                    predictions[ix]=m.predict_t(net,Xb[ix]).numpy()
                preds.append(predictions); epochs.append(dict(window=label,h=h,scale=scale,seed=seed,**info))
            P=np.mean(preds,axis=0).astype(np.float64)*sd2+mu2
            for j,leg in enumerate(['cs','cp']): q[f'Y_{leg}_{scale}__frozen__N23']=P[:,j]
            print('SIGNAL',label,h,scale,flush=True)
        for tm in testmonths:
            path=args.output/args.protocol/'signal'/f'{tm}_h{h}.parquet'; path.parent.mkdir(parents=True,exist_ok=True)
            q[q.month==tm].to_parquet(path,index=False)
    path=args.output/args.protocol/'diagnostics';path.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(trial).to_csv(path/f'{label}_trials.csv',index=False)
    pd.DataFrame(coefs).to_csv(path/f'{label}_coef.csv',index=False)
    (path/f'{label}_epochs.json').write_text(json.dumps(epochs,default=str))
    (path/f'{label}_training.json').write_text(json.dumps(dict(train=trainmonths,test=testmonths,n_train=int(tr.sum()),purge_seconds=int(e.start[te].min()-e.start[tr].max())),indent=2))

def delay(c,t,args,trainmonths,testmonths,label):
    import pandas as pd
    import numpy as np
    import json
    months=trainmonths+testmonths
    validate(args.sample,months)
    # Prepared event cache uses the exact delay23 entry/exit and target builder.
    # For a formal release prepare these with prepare.py after authorization.
    cache=ROOT/'wf_v24_delay23' if args.sample=='pseudo2025' else args.output/'prepared'
    paths=[cache/'cache'/f'{tm}.parquet' for tm in months]
    audit(args.output,label+'_delay',args.sample,months,paths)
    e=pd.concat([pd.read_parquet(p) for p in paths],ignore_index=True)
    e.attrs['raw_month_ends']={mo:json.loads((cache/'checks'/f'build_{mo}.json').read_text())['raw_end'] for mo in months}
    tr0=c.trainmask(e,trainmonths); it0=c.trainmask(e,trainmonths[:10]); iv0=e.month.isin(trainmonths[10:]).to_numpy(); te=e.month.isin(testmonths).to_numpy()
    X=e[c.FULL]; parts=[]
    for h in [1,5]:
        q=e.loc[te,['event_id','month','day','start','sign','driver','D']].reset_index(drop=True);q['h']=h
        for L in [0,1,2]:
            for name in ['g','no_entry','boundary']:q[f'{name}_L{L}']=e.loc[te,f'{name}_L{L}_h{h}'].to_numpy()
            ok=np.isfinite(e[f'y_{L}_{h}_cs'])&np.isfinite(e[f'y_{L}_{h}_cp']);tr=tr0&ok;it=it0&ok;iv=iv0&ok
            prep=c.Prep().fit(X,tr); inner=c.Prep().fit(X,it)
            A=prep.transform(X,tr);B=prep.transform(X,te);C=inner.transform(X,it);V=inner.transform(X,iv)
            ai=[j for j in range(1,A.shape[1]) if A[:,j].std()>1e-12];ci=[j for j in range(1,C.shape[1]) if C[:,j].std()>1e-12]
            for leg in ['cs','cp']:
                yr=e[f'y_{L}_{h}_{leg}'].to_numpy();y=c.clipy(yr[tr]);v=c.clipy(yr[it]);mu=y.mean();sd=y.std() or 1.;cm=v.mean();cs=v.std() or 1.
                q[f'p_{L}_{leg}_O23']=c.ols(A[:,[0]+ai],y,B[:,[0]+ai])[0]
                trials=[t.tune(C[:,ci],(v-cm)/cs,V[:,ci],(yr[iv]-cm)/cs,conf,600) for conf in t.EXP];r=min(trials,key=lambda z:z['loss'])
                model=t.HistGradientBoostingRegressor(**t.params((r['lr'],r['leaves'],r['depth'])),max_iter=r['best_iter'])
                model.fit(A[:,ai],(y-mu)/sd);q[f'p_{L}_{leg}_T23']=model.predict(B[:,ai])*sd+mu
            for model in ['O23','T23']:q[f'x_{model}_L{L}']=q[f'p_{L}_cs_{model}']+q[f'p_{L}_cp_{model}']
            print('DELAY',label,h,L,flush=True)
        parts.append(q)
    q=pd.concat(parts,ignore_index=True)
    for tm in testmonths:
        path=args.output/args.protocol/'monthly'/f'{tm}.parquet';path.parent.mkdir(parents=True,exist_ok=True);q[q.month==tm].to_parquet(path,index=False)

def main():
    p=parser(__doc__);p.add_argument('--protocol',choices=['A','B'],default='A');p.add_argument('--kind',choices=['signal','delay','both'],default='both');p.add_argument('--index',type=int)
    args=authorize(p.parse_args());c,t,m=dependencies()
    tests=[args.months[args.index]] if args.index is not None else args.months
    fixed=months_between('2024-01','2024-12') if args.sample=='pseudo2025' else months_between('2025-01','2025-12')
    validate(args.sample,fixed)
    windows=[(previous(tm),[tm],tm) for tm in tests] if args.protocol=='A' else [(fixed,tests,'fixed')]
    for trainmonths,testmonths,label in windows:
        if args.kind in ('signal','both'):train(c,t,m,args,trainmonths,testmonths,label)
        if args.kind in ('delay','both'):delay(c,t,args,trainmonths,testmonths,label)

if __name__=='__main__':main()
