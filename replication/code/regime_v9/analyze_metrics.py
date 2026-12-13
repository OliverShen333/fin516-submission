# Resolve all research paths through the public package configuration.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / 'config.py').is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import analytic as _parity
_fin_sys.path.insert(0, str(_fin_package.parent))
from replication.code.driver_v8.atomic import atomic_csv, atomic_parquet
_fin_sys.path.insert(0, str(_fin_package.parent))
"""Parallel unit: one horizon; pooled evaluation from serialized predictions."""
import sys,json,os
from replication.code.regime_v9.common import *

def main(h):
    df=readpred('roll',h);rng=np.random.default_rng(20261202+10*h)
    cache={};rows=[];diffs=[];recovery=[];importance=[];strata=[];dk=[];monthly=[];expcompare=[];loo=[]
    period_part=os.environ.get('V9_PERIOD_PART')=='1';finish=os.environ.get('V9_STAGE')=='finish'
    selected=[list(PERIODS)[int(sys.argv[1])%6]] if period_part else list(PERIODS)
    if finish:
        for p in PERIODS:
            store=np.load(PARTS/f'metric_cache_h{h}_{p}.npz')
            for key in store.files:
                if key.endswith('::point'):
                    _,t,l,_=key.split('::');prefix=p+'::'+t+'::'+l
                    cache[p,t,l]=(store[prefix+'::point'],store[prefix+'::bootstrap'])
        for name,dest in [('period_metrics',rows),('group_importance_by_period',importance),('stratified_r2',strata),('dk_weighted_r2',dk)]:
            for p in PERIODS:dest.extend(pd.read_csv(PARTS/f'{name}_h{h}_{p}.csv').to_dict('records'))
    for p in ([] if finish else selected):
        # Disjoint PCG64 substreams permit reproducible independent period tasks.
        rng=np.random.Generator(np.random.PCG64(20261202+10*h).jumped(list(PERIODS).index(p)))
        sub=df.loc[mask(df,p)]
        for t in TARGETS:
            for l in ['B1s','FULL1s']:
                a=daily_metrics(sub,t,l);v=metric_values(a.sum(0));bs=metric_values(boot(a,h,rng));cache[p,t,l]=(v,bs)
                row=dict(period=p,horizon=h,target=t,layer=l,n=len(sub),interval_scope='Intervals exclude rank and group-estimation uncertainty')
                for j,m in enumerate(METRICS):
                    lo,hi=ci(bs[:,j]);row.update({m:v[j],m+'_ci_lo':lo,m+'_ci_hi':hi})
                rows.append(row)
        for scale in ['norm','bps']:
            legs=[]
            for leg in ['cs','cp']:
                t=f'Y_{leg}_{scale}';y=sub[t+'_actual'].to_numpy()
                legs.extend([squared(y,sub[t+'_B1s_own'].to_numpy())-squared(y,sub[t+'_B1s'].to_numpy()),squared(y,sub[t+'_L0'].to_numpy())])
            a=sums_by_day(sub,legs)[1];s=a.sum(0);b=boot(a,h,rng)
            point=100*np.array([s[0]/s[1],s[2]/s[3],s[0]/s[1]-s[2]/s[3]])
            bs=100*np.column_stack([b[:,0]/b[:,1],b[:,2]/b[:,3],b[:,0]/b[:,1]-b[:,2]/b[:,3]])
            for j,m in enumerate(['inc_spot','inc_perp','diff']):
                row=dict(period=p,horizon=h,target=scale,layer='B1s_own_to_B1s',metric=m,value=point[j],ci_lo=ci(bs[:,j])[0],ci_hi=ci(bs[:,j])[1],n=len(sub),unit='pp')
                rows.append(row);cache[p,scale,m]=(np.array([point[j]]),bs[:,j,None])
        for t in TARGETS:
            y=sub[t+'_actual'].to_numpy();st=squared(y,sub[t+'_L0'].to_numpy())
            full=squared(y,sub[t+'_FULL1s'].to_numpy())
            arrays=[st,full]+[squared(y,sub[t+'_DROP_'+g].to_numpy()) for g in GROUPS]
            a=sums_by_day(sub,arrays)[1];s=a.sum(0);b=boot(a,h,rng)
            for j,g in enumerate(GROUPS):
                vals=(b[:,j+2]-b[:,1])/b[:,0];lo,hi=ci(vals)
                importance.append(dict(period=p,horizon=h,target=t,group=g,n=len(sub),delta_r2=(s[j+2]-s[1])/s[0],ci_lo=lo,ci_hi=hi))
            if t.endswith('_norm'):
                for l in ['B1s','FULL1s']:
                    se=squared(y,sub[t+'_'+l].to_numpy())
                    for k in [0,1,2]:
                        w=sub.D.to_numpy()**k
                        dk.append(dict(period=p,horizon=h,target=t,layer=l,k=k,n=len(sub),r2=1-np.sum(w*se)/np.sum(w*st),note='Fixed normalized model and L0; D-squared weighting differs from refitting the bp model'))
        sub=sub.assign(D_bin=pd.cut(sub.D,[-np.inf,.5,1,2,4,np.inf],labels=['<0.5','0.5–1','1–2','2–4','≥4'],right=False))
        for (db,driver),ss in sub.groupby(['D_bin','driver'],observed=True):
            for t in TARGETS:
                y=ss[t+'_actual'].to_numpy();st=squared(y,ss[t+'_L0'].to_numpy()).sum()
                for l in ['B1s','FULL1s']:
                    strata.append(dict(period=p,horizon=h,target=t,layer=l,D_bin=db,driver=driver,n=len(ss),small_sample=len(ss)<5000,r2=1-squared(y,ss[t+'_'+l].to_numpy()).sum()/st))
    if period_part:
        p=selected[0];arrays={}
        for (pp,t,l),(v,b) in cache.items():arrays[pp+'::'+t+'::'+l+'::point']=v;arrays[pp+'::'+t+'::'+l+'::bootstrap']=b
        np.savez_compressed(PARTS/f'metric_cache_h{h}_{p}.npz',**arrays)
        for name,data in [('period_metrics',rows),('group_importance_by_period',importance),('stratified_r2',strata),('dk_weighted_r2',dk)]:
            atomic_csv(pd.DataFrame(data), PARTS/f'{name}_h{h}_{p}.csv',index=False)
        print('period part complete',h,p,flush=True);return
    for new,old in PAIRS:
        for t in TARGETS:
            for l in ['B1s','FULL1s']:
                v,b=cache[new,t,l];v0,b0=cache[old,t,l]
                for j,m in enumerate(METRICS):
                    lo,hi=ci(b[:,j]-b0[:,j]);rel,label=r1(v0[j],v[j],(lo,hi))
                    diffs.append(dict(comparison=new+'-'+old,horizon=h,target=t,layer=l,metric=m,earlier=v0[j],later=v[j],difference=v[j]-v0[j],ci_lo=lo,ci_hi=hi,relative_change=rel,verdict=label,interval_scope='Intervals exclude rank and group-estimation uncertainty' if m in ['rank_ic','quintile_spread'] else 'Fully re-estimated by day'))
        for scale in ['norm','bps']:
            for m in ['inc_spot','inc_perp','diff']:
                v,b=cache[new,scale,m];v0,b0=cache[old,scale,m];lo,hi=ci((b-b0)[:,0]);rel,label=r1(v0[0],v[0],(lo,hi))
                diffs.append(dict(comparison=new+'-'+old,horizon=h,target=scale,layer='B1s_own_to_B1s',metric=m,earlier=v0[0],later=v[0],difference=v[0]-v0[0],ci_lo=lo,ci_hi=hi,relative_change=rel,verdict=label))
    for row in [r for r in diffs if r['comparison']=='P1-P0']:
        t,l,m=row['target'],row['layer'],row['metric'];key=m if l=='B1s_own_to_B1s' else l;j=0 if l=='B1s_own_to_B1s' else METRICS.index(m)
        d0=cache['P0',t,key][0][j];d1=cache['P1',t,key][0][j]
        for p in ['P2a','P2b','P2c']:
            x=cache[p,t,key][0][j]
            recovery.append(dict(period=p,horizon=h,target=t,layer=l,metric=m,p0=d0,p1=d1,value=x,position=(x-d0)/(d1-d0) if d1!=d0 else np.nan,relative_to_p0=(x-d0)/abs(d0) if d0 else np.nan,verdict=r3(d0,d1,x,row['verdict']),formal_r3=p=='P2c'))
    exp=readpred('exp',h)
    assert np.array_equal(df.event_id,exp.event_id)
    for p in PERIODS:
        sel=mask(df,p);sr=df.loc[sel];se=exp.loc[sel]
        for t in TARGETS:
            y=sr[t+'_actual'].to_numpy();ye=se[t+'_actual'].to_numpy();assert _parity.matches(ye,y)
            for l in ['L0','B1s','FULL1s']:
                a=sums_by_day(sr,[squared(y,sr[t+'_'+l].to_numpy()),squared(y,sr[t+'_L0'].to_numpy()),squared(y,se[t+'_'+l].to_numpy()),squared(y,se[t+'_L0'].to_numpy())])[1]
                s=a.sum(0);b=boot(a,h,rng);roll=1-s[0]/s[1];expand=1-s[2]/s[3];lo,hi=ci(b[:,0]/b[:,1]-b[:,2]/b[:,3])
                expcompare.append(dict(period=p,horizon=h,target=t,layer=l,n=len(sr),rolling_r2=roll,expanding_r2=expand,difference=expand-roll,ci_lo=lo,ci_hi=hi))
    for mode,data in [('roll',df),('exp',exp)]:
        layers=['L0']+[c[len(TARGETS[0])+1:] for c in data if c.startswith(TARGETS[0]+'_') and c not in [TARGETS[0]+'_actual',TARGETS[0]+'_L0']]
        for month,sub in data.groupby('month',sort=True):
            for t in TARGETS:
                y=sub[t+'_actual'].to_numpy();st=squared(y,sub[t+'_L0'].to_numpy()).sum()
                for l in layers:
                    if t+'_'+l not in sub:continue
                    x=sub[t+'_'+l].to_numpy()
                    monthly.append(dict(mode=mode,month=month,horizon=h,target=t,layer=l,n=len(sub),r2=1-squared(y,x).sum()/st,ic=np.corrcoef(x,y)[0,1] if np.std(x)>0 else np.nan))
    for p in ['P0','P1','P2']:
        data=pd.read_parquet(ROOT/'wf_v9_K5S_loo'/'tasks'/f'{p}_h{h}_main_preds.parquet');sr=df.loc[mask(df,p)]
        assert set(data.event_id)==set(sr.event_id)
        for t in TARGETS:
            y=data[t+'_actual'].to_numpy();yr=sr[t+'_actual'].to_numpy()
            for l in ['L0','B1s','FULL1s']:
                score=1-squared(y,data[t+'_'+l].to_numpy()).sum()/squared(y,data[t+'_L0'].to_numpy()).sum()
                wf=1-squared(yr,sr[t+'_'+l].to_numpy()).sum()/squared(yr,sr[t+'_L0'].to_numpy()).sum();ratio,label=r4(wf,score)
                loo.append(dict(period=p,horizon=h,target=t,layer=l,n=len(data),loo_r2=score,rolling_r2=wf,ratio=ratio,verdict=label))
    for row in diffs:row['relative_change_status']='relative change defined' if np.isfinite(row['relative_change']) else 'relative change undefined'
    for name,data in [('period_metrics',rows),('period_differences',diffs),('recovery',recovery),('group_importance_by_period',importance),('stratified_r2',strata),('dk_weighted_r2',dk),('monthly_series',monthly),('expanding_vs_rolling',expcompare),('leave_one_period_out',loo)]:write(data,name,h)
    print('metrics complete',h,flush=True)
if __name__=='__main__':main([1,5,60][int(sys.argv[1])//6 if os.environ.get('V9_PERIOD_PART')=='1' else int(sys.argv[1])])
