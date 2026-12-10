"""Reusable event-prediction trading grid, with entry-time dated costs.

Accepts any wf directory containing monthly/MONTH.parquet in delay23 schema.
All eight thresholds are disclosed. No optimization or threshold selection.
"""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import argparse
import numpy as np
import pandas as pd
from numba import njit
from safety import BASE,ROOT,RESULT,parser,authorize,audit
from metrics import weights

THETA=['all','0','0.25','0.5','1','2','3','5']

@njit(cache=True)
def weighted_medians(prefix,w,values):
    out=np.empty(len(w))
    for r in range(len(w)):
        total=0
        for j in range(w.shape[1]):total+=prefix[-1,j]*w[r,j]
        if total==0:
            out[r]=np.nan;continue
        answers=np.empty(2)
        for a in range(2):
            target=(total-1)//2+1 if a==0 else total//2+1
            lo=0;hi=len(values)-1
            while lo<hi:
                mid=(lo+hi)//2;n=0
                for j in range(w.shape[1]):n+=prefix[mid,j]*w[r,j]
                if n>=target:hi=mid
                else:lo=mid+1
            answers[a]=values[lo]
        out[r]=(answers[0]+answers[1])/2
    return out

def boot_stats(v,di,w):
    nd=w.shape[1]
    if not len(v):return dict(mean=np.nan,median=np.nan,positive_share=np.nan,mean_lo=np.nan,mean_hi=np.nan,median_lo=np.nan,median_hi=np.nan,positive_share_lo=np.nan,positive_share_hi=np.nan)
    a=np.column_stack([np.bincount(di,minlength=nd),np.bincount(di,weights=v,minlength=nd),np.bincount(di,weights=v>0,minlength=nd)])
    sim=w@a
    with np.errstate(divide='ignore',invalid='ignore'):mean=sim[:,1]/sim[:,0];pos=sim[:,2]/sim[:,0]
    order=np.argsort(v,kind='stable');prefix=np.zeros((len(v),nd),dtype=np.int32);prefix[np.arange(len(v)),di[order]]=1;np.cumsum(prefix,axis=0,out=prefix)
    med=weighted_medians(prefix,w,v[order])
    out=dict(mean=float(v.mean()),median=float(np.median(v)),positive_share=float((v>0).mean()))
    for name,z in [('mean',mean),('median',med),('positive_share',pos)]:out[name+'_lo'],out[name+'_hi']=np.nanquantile(z,[.025,.975])
    return out

def costs(df,L):
    ref=pd.read_csv(BASE/'results/2026-12-05_delay23/tables/cost_scenarios.csv').set_index('scenario')
    assert ref.cost_bp.to_dict()=={'retail_outside':28.,'retail_zero':8.,'VIP9_outside':11.4,'VIP9_zero':3.4}
    side=pd.read_csv(BASE/'results/2026-12-05_delay23/tables/period_cost_side_by_side.csv',usecols=['group','retail_dated_cost_bp','VIP9_dated_cost_bp']).drop_duplicates()
    for group,retail,vip in [('zero_fee',8.,3.4),('pre_zero_documented',28.,11.4),('post_zero_documented',28.,11.4)]:
        row=side[side.group==group]
        assert len(row)==1 and float(row.iloc[0].retail_dated_cost_bp)==retail and float(row.iloc[0].VIP9_dated_cost_bp)==vip
    windows=pd.read_csv(BASE/'results/2026-12-04_binance_fees/tables/zero_fee_windows.csv')
    r=windows[(windows.venue=='spot')&(windows.pair_scope=='BTCUSDT')].iloc[0]
    start=pd.Timestamp(r.start).timestamp();end=pd.Timestamp(r.end).timestamp()
    ts=df.start.to_numpy()+L;zero=(ts>=start)&(ts<end)
    result={}
    for path,outer,inner in [('retail_dated','retail_outside','retail_zero'),('VIP9_dated','VIP9_outside','VIP9_zero')]:
        result[path]=(np.where(zero,ref.loc[inner,'cost_bp'],ref.loc[outer,'cost_bp']),np.ones(len(df),bool))
    for name,row in ref.iterrows():result[name]=(np.full(len(df),row.cost_bp),zero if name.endswith('_zero') else ~zero)
    return result

def run(args):
    global RESULT
    RESULT=args.result
    predroot=args.predictions or args.output/'A'
    paths=[]
    for m in args.months:
        candidates=[predroot/'monthly'/f'{m}.parquet',predroot/f'{m}.parquet',predroot/'events'/f'{m}.parquet']
        selected=next((p for p in candidates if p.is_file()),None)
        if selected is None:raise FileNotFoundError(f'No event-prediction parquet for {m} in {predroot}; accepted monthly/, events/, or flat layout')
        paths.append(selected)
    audit(args.output,'trading_'+args.tag,args.sample,args.months,paths)
    df=pd.concat([pd.read_parquet(p) for p in paths],ignore_index=True)
    required={'event_id','month','day','start','h'}|{f'g_L{L}' for L in [0,1,2]}|{f'x_{model}_L{L}' for model in ['O23','T23'] for L in [0,1,2]}
    if not required<=set(df):raise ValueError('Event prediction schema lacks: '+str(sorted(required-set(df))))
    if not set(df.month.unique())<=set(args.months):raise ValueError('DENIED: unlisted month in prediction input')
    rows=[];checks=[];examples=[]
    # Segment each year as well as pooled and monthly; identical full-year views
    # are intentionally retained for old summary reconciliation.
    groups=[('pooled','ALL',df)]+[('month',m,df[df.month==m]) for m in args.months]
    for scope,month,part in groups:
        for h in [1,5]:
            d=part[part.h==h];days,di=np.unique(d.day.astype(str),return_inverse=True)
            seed=20261206 if scope=='month' else 20262405
            w=weights(len(days),h,3 if scope=='month' else 7,seed)
            for L in [0,1,2]:
                g=d[f'g_L{L}'].to_numpy();scenarios=costs(d,L)
                for model in ['O23','T23']:
                    x=d[f'x_{model}_L{L}'].to_numpy()
                    for theta in THETA:
                        mask=(x>=(-np.inf if theta=='all' else float(theta)))&np.isfinite(g)
                        raw=boot_stats(g[mask],di[mask],w)
                        common=dict(scope=scope,month=month,h=h,L=L,model=model,theta=theta,n=int(mask.sum()),disclosure='disclosure only' if mask.sum()<1000 else 'evidence_eligible',tradable=L>0,block_days=3 if scope=='month' else 7,seed=seed)
                        rows.append(dict(**common,scenario='gross',cost_mean=0.,**raw))
                        for scenario,(cost,eligible) in scenarios.items():
                            z=mask&eligible;n=int(z.sum());v=g[z]-cost[z]
                            # Constant event costs shift every bootstrap mean and median
                            # exactly; positive shares need their own daily sums.
                            if n and np.ptp(cost[z])==0 and np.array_equal(z,mask):
                                c=float(cost[z][0]);stat={**raw,'mean':raw['mean']-c,'median':raw['median']-c,'mean_lo':raw['mean_lo']-c,'mean_hi':raw['mean_hi']-c,'median_lo':raw['median_lo']-c,'median_hi':raw['median_hi']-c,'positive_share':float((v>0).mean())}
                                cnt=np.bincount(di[z],minlength=len(days));pos=np.bincount(di[z],weights=v>0,minlength=len(days))
                                with np.errstate(divide='ignore',invalid='ignore'):bs=(w@pos)/(w@cnt)
                                stat['positive_share_lo'],stat['positive_share_hi']=np.nanquantile(bs,[.025,.975])
                            else:stat=boot_stats(v,di[z],w)
                            cm=float(cost[z].mean()) if n else np.nan;gm=float(g[z].mean()) if n else np.nan
                            err=abs(stat['mean']-(gm-cm)) if n else 0.
                            checks.append(dict(scope=scope,month=month,h=h,L=L,model=model,theta=theta,scenario=scenario,n=n,max_abs_error=err,passed=err<1e-9))
                            row={**common,'n':n,'disclosure':'disclosure only' if n<1000 else 'evidence_eligible','scenario':scenario,'cost_mean':cm,'gross_mean_same_subset':gm,**stat};rows.append(row)
                            if scope=='pooled' and h==5 and L==1 and model=='T23' and theta in ['all','0'] and scenario=='retail_dated':
                                # Independent scalar summation, outside bootstrap/aggregation.
                                ids=np.flatnonzero(z);independent=sum(float(g[j])-float(cost[j]) for j in ids)/len(ids) if len(ids) else np.nan
                                examples.append(dict(theta=theta,n=n,independent=independent,computed=stat['mean'],error=abs(independent-stat['mean'])))
                        print('TRADE',scope,month,h,L,model,theta,flush=True)
    tab=RESULT/'tables';data=pd.DataFrame(rows);data.to_csv(tab/f'trading_{args.tag}.csv',index=False)
    pd.DataFrame(checks).to_csv(tab/f'net_identity_{args.tag}.csv',index=False);pd.DataFrame(examples).to_csv(tab/f'net_independent_{args.tag}.csv',index=False)
    data[(data.scenario!='gross')&(data['mean']>0)].to_csv(tab/f'any_positive_net_{args.tag}.csv',index=False)
    if args.sample=='pseudo2025':
        old=pd.read_csv(BASE/'results/2026-12-05_delay23/tables/summary.csv',dtype={'theta':str});old=old[(old.selection=='delay')&(old.group_type=='year')&(old.group=='2025')]
        gross=data[(data.scope=='pooled')&(data.scenario=='gross')]
        j=gross.merge(old,left_on=['h','L','model','theta'],right_on=['h','L','base_model','theta'],suffixes=('','_reference'))
        j['n_error']=j.n-j.n_reference;j['mean_error']=j['mean']-j.mean_g;j['median_error']=j['median']-j.median_g
        j['same_month_scope']=len(args.months)==12
        j['passed']=(j.n_error==0)&(abs(j.mean_error)<1e-9)&(abs(j.median_error)<1e-9)
        j.to_csv(tab/f'gross_reference_{args.tag}.csv',index=False)
    assert all(r['passed'] for r in checks)
    assert all(r['error']<1e-9 for r in examples)
    if args.tag=='drill' and args.sample=='pseudo2025':
        import copy
        pilot=copy.copy(args);pilot.months=[args.months[0]];pilot.tag='pilot_v2'
        run(pilot)

if __name__=='__main__':
    p=parser(__doc__);p.add_argument('--predictions',type=lambda s:__import__('pathlib').Path(s));p.add_argument('--tag',default='drill')
    run(authorize(p.parse_args(),training=False))
