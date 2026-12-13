"""Independent NET implementation: fixed D23 predictions, development months only."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
from pathlib import Path
import argparse, hashlib, json, os, time, math
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

BASE=Path(_fin_config.resolve('repo', ''))
RES=BASE/'results/2026-12-05_net_returns_grid'
SRC=Path(_fin_config.resolve('data', 'derived/signal_dataset_v1/wf_v24_delay23'))
MONTHS=[f'{y}-{m:02d}' for y in range(2021,2026) for m in range(1,13)]
THETA=['all','0','0.25','0.5','1','2','3','5']
SEED=20262405
REPS=9999
SEGMENTS=['early_conditional','pre_zero_documented','zero_fee','post_zero_documented','later_unknown']
EDGES=[int(pd.Timestamp(s,tz='UTC').timestamp()) for s in ['2021-12-21 06:00','2022-07-08 14:00','2023-03-22','2023-06-01']]
CONF=['continuity conditional','documented','high','documented','UNKNOWN']
COST={'retail_outside':28.,'retail_zero':8.,'VIP9_outside':11.4,'VIP9_zero':3.4}

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def write(rows,name,out):
    df=rows if isinstance(rows,pd.DataFrame) else pd.DataFrame(rows)
    df.to_csv(out/name,index=False)
    return df

def bootstrap_weights(nd):
    """Exact D23 non-circular block stream, represented as daily frequencies."""
    b=min(7,nd); nb=math.ceil(nd/b)
    starts=np.random.default_rng(SEED).integers(0,nd-b+1,size=(REPS,nb))
    w=np.zeros((REPS,nd),dtype=np.float64)
    for a in range(0,REPS,128):
        z=min(a+128,REPS)
        ix=(starts[a:z,:,None]+np.arange(b)).reshape(z-a,-1)[:,:nd]
        np.add.at(w,(np.arange(a,z)[:,None],ix),1)
    return w

def calculate(d,model,L,h,group_type,group,scenarios):
    x=d[f'x_{model}_L{L}'].to_numpy();g=d[f'g_L{L}'].to_numpy()
    _,di=np.unique(d.day.astype(str),return_inverse=True); nd=di.max()+1
    w=bootstrap_weights(nd); valid=np.isfinite(g)
    zero=(d.start.to_numpy()+L>=EDGES[1])&(d.start.to_numpy()+L<EDGES[2])
    costs=[np.where(zero,COST['retail_zero'],COST['retail_outside']) if s=='retail_dated' else np.where(zero,COST['VIP9_zero'],COST['VIP9_outside']) if s=='VIP9_dated' else np.full(len(d),COST[s]) for s in scenarios]
    # count, gross sum, gross-positive count, then cost sum/net-positive count per scenario.
    width=3+2*len(scenarios);daily=np.zeros((nd,len(THETA)*width)); masks=[]
    for j,t in enumerate(THETA):
        sel=x>=(-np.inf if t=='all' else float(t));m=sel&valid;masks.append((sel,m))
        vals=[np.ones(m.sum()),g[m],(g[m]>0).astype(float)]
        for c in costs:vals.extend([c[m],(g[m]-c[m]>0).astype(float)])
        for k,v in enumerate(vals):daily[:,j*width+k]=np.bincount(di[m],weights=v,minlength=nd)
    sims=(w@daily).reshape(REPS,len(THETA),width)
    rows=[]
    for j,t in enumerate(THETA):
        sel,m=masks[j];v=g[m];n=len(v);ss=sims[:,j];den=ss[:,0]
        good=den>0
        def bounds(num):
            return np.quantile(num[good]/den[good],[.025,.975]) if good.any() else (np.nan,np.nan)
        glo,ghi=bounds(ss[:,1]);plo,phi=bounds(ss[:,2])
        for ci,(s,c) in enumerate(zip(scenarios,costs)):
            net=v-c[m];costsum=ss[:,3+2*ci]
            nlo,nhi=bounds(ss[:,1]-costsum);qlo,qhi=bounds(ss[:,4+2*ci])
            gm=v.mean() if n else np.nan;nm=net.mean() if n else np.nan;cm=c[m].mean() if n else np.nan
            seg=np.searchsorted(EDGES,d.start.to_numpy()[m]+L,side='right')
            rows.append(dict(model=model,h=h,L=L,theta=t,group_type=group_type,group=str(group),scenario=s,n_group=len(d),n_selected=int(sel.sum()),n=n,n_days=int(nd),mean_g=gm,median_g=np.median(v) if n else np.nan,positive_share=np.mean(v>0) if n else np.nan,mean_g_lo=glo,mean_g_hi=ghi,positive_share_lo=plo,positive_share_hi=phi,mean_cost=cm,mean_net=nm,median_net=np.median(net) if n else np.nan,net_positive_share=np.mean(net>0) if n else np.nan,mean_net_lo=nlo,mean_net_hi=nhi,net_positive_share_lo=qlo,net_positive_share_hi=qhi,net_upper_below_zero=bool(nhi<0),disclosure_only=bool(n<1000),disclosure_label='disclosure only' if n<1000 else '',identity_error=nm-(gm-cm),bootstrap_reps=REPS,bootstrap_valid_reps=int(good.sum()),bootstrap_seed=SEED,block_days=min(7,nd),confidence='; '.join(CONF[k] for k in sorted(set(seg)))))
    return rows

def load(months,out):
    frames=[];manifest=[];schemas=[]
    cols=['event_id','h','day','start']+[f'{a}_L{L}' for L in [0,1,2] for a in ['g','x_O23','x_T23']]
    for mo in months:
        assert mo in MONTHS,'month outside explicit development allowlist'
        p=SRC/'monthly'/f'{mo}.parquet'
        names=pq.read_schema(p).names;schemas.append(dict(path=str(p),columns=names));manifest.append(dict(path=str(p),sha_before=sha(p)))
        present=[c for c in cols if c in names]; d=pd.read_parquet(p,columns=present)
        for h in [1,5]:
            z=d[d.h==h].copy();assert z.event_id.is_unique
            missing=[c for c in cols if c not in names]
            if missing:
                cp=SRC/'cache'/f'{mo}.parquet';cn=pq.read_schema(cp).names
                mapping={f'{c}_h{h}':c for c in missing};assert set(mapping).issubset(cn)
                cache=pd.read_parquet(cp,columns=['event_id']+list(mapping)).rename(columns=mapping)
                z=z.merge(cache,on='event_id',how='left',validate='one_to_one',indicator=True);assert (z._merge=='both').all()
                manifest.append(dict(path=str(cp),sha_before=sha(cp)));schemas.append(dict(path=str(cp),columns=cn))
            assert (pd.to_datetime(z.start,unit='s',utc=True).dt.strftime('%Y-%m')==mo).all()
            frames.append(z)
    (out/'schemas.json').write_text(json.dumps(schemas,indent=2))
    return pd.concat(frames,ignore_index=True),manifest

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--pilot',action='store_true');ap.add_argument('--months',nargs='+');args=ap.parse_args()
    months=args.months or (MONTHS[:1] if args.pilot else MONTHS)
    assert months and all(m in MONTHS for m in months)
    out=RES/('checks/pilot' if args.pilot else 'tables');out.mkdir(parents=True,exist_ok=True)
    start=time.time();df,manifest=load(months,out); mainrows=[]; segrows=[]; yearrows=[]; windowrows=[]; costrows=[]; monthly=[]; naive=[]
    write(manifest,'input_hashes_before.csv',out)
    for h in [1,5]:
        d=df[df.h==h].reset_index(drop=True)
        month_keys=pd.to_datetime(d.start,unit='s',utc=True).dt.strftime('%Y-%m').to_numpy()
        for L in [0,1,2]:
            entry=d.start.to_numpy()+L; si=np.searchsorted(EDGES,entry,side='right');yr=pd.to_datetime(entry,unit='s',utc=True).year;zero=si==2
            valid=np.isfinite(d[f'g_L{L}'])
            for k,label in enumerate(SEGMENTS):
                for s in ['retail_dated','VIP9_dated']:
                    c=COST[('retail' if s=='retail_dated' else 'VIP9')+('_zero' if k==2 else '_outside')]
                    costrows.append(dict(h=h,L=L,scenario=s,segment=label,confidence=CONF[k],n_events=int((si==k).sum()),n_valid=int(((si==k)&valid).sum()),mean_cost=c))
                    raw=('retail' if s=='retail_dated' else 'VIP9')+('_zero' if k==2 else '_outside')
                    costrows.append(dict(h=h,L=L,scenario=raw,segment=label,confidence=CONF[k],n_events=int((si==k).sum()),n_valid=int(((si==k)&valid).sum()),mean_cost=COST[raw]))
            for model in ['O23','T23']:
                rows=calculate(d,model,L,h,'all','all',['retail_dated','VIP9_dated']);mainrows.extend(rows)
                for k,label in enumerate(SEGMENTS):
                    if (si==k).any():segrows.extend(calculate(d[si==k],model,L,h,'fee_segment',label,['retail_dated','VIP9_dated']))
                for y in sorted(set(yr)):
                    yearrows.extend(calculate(d[yr==y],model,L,h,'year',y,['retail_dated','VIP9_dated']))
                for iszero,suffix in [(False,'outside'),(True,'zero')]:
                    if (zero==iszero).any():windowrows.extend(calculate(d[zero==iszero],model,L,h,'applicable_window',suffix,[f'retail_{suffix}',f'VIP9_{suffix}']))
                if L==1:
                    for mo in months:
                        md=d[month_keys==mo]
                        for t in ['all','0','1','2']:
                            x=md[f'x_{model}_L1'];g=md.g_L1;mask=(x>=(-np.inf if t=='all' else float(t)))&np.isfinite(g)
                            monthly.append(dict(month=mo,h=h,model=model,theta=t,n=int(mask.sum()),mean_g=g[mask].mean()))
                if (model,h,L) in [('O23',1,0),('T23',5,1)]:
                    t='all' if L==0 else '2';vals=[];nets=[];countsel=0
                    for rec in d.to_dict('records'):
                        if rec[f'x_{model}_L{L}']>=(-np.inf if t=='all' else float(t)):
                            countsel+=1;g=rec[f'g_L{L}']
                            if math.isfinite(g):
                                vals.append(g);e=rec['start']+L;c=8. if EDGES[1]<=e<EDGES[2] else 28.;nets.append(g-c)
                    match=next(r for r in rows if r['theta']==t and r['scenario']=='retail_dated')
                    naive.append(dict(model=model,h=h,L=L,theta=t,n=len(vals),n_selected=countsel,n_error=len(vals)-match['n'],mean_g_error=math.fsum(vals)/len(vals)-match['mean_g'],mean_net_error=math.fsum(nets)/len(nets)-match['mean_net']))
                print('COMBO',h,L,model,'seconds',round(time.time()-start,2),flush=True)
    grid=write(mainrows,'gross_net_grid.csv',out);seg=write(segrows,'gross_net_by_segment.csv',out);year=write(yearrows,'gross_net_by_year.csv',out);win=write(windowrows,'gross_net_applicable_windows.csv',out)
    write(year[year.group=='2025'],'crosscheck_2025.csv',out);write(costrows,'cost_applied_summary.csv',out);nv=write(naive,'naive_recalculation.csv',out)
    assert (nv.n_error==0).all() and nv[['mean_g_error','mean_net_error']].abs().max().max()<1e-9
    allrows=pd.concat([grid,seg,year,win],ignore_index=True);write(allrows[allrows.mean_net>0],'any_positive_net.csv',out)
    identities=allrows[['model','h','L','theta','group_type','group','scenario','identity_error']].copy();identities['passed']=identities.identity_error.fillna(0).abs()<1e-9;write(identities,'identity_checks.csv',out);assert identities.passed.all()
    src=pd.read_csv(BASE/'results/2026-12-05_delay23/tables/cost_scenarios.csv')
    costs=pd.DataFrame([dict(scenario=s,cost_bp=c) for s,c in COST.items()]).merge(src[['scenario','cost_bp']],on='scenario',suffixes=('','_source'),validate='one_to_one');costs['passed']=costs.cost_bp==costs.cost_bp_source;write(costs,'cost_reconciliation.csv',out);assert costs.passed.all()
    if not args.pilot and months==MONTHS:
        old=pd.read_csv(BASE/'results/2026-12-05_delay23/tables/summary.csv',dtype={'theta':str});old=old[(old.group_type=='all')&(old.selection=='delay')].rename(columns={'base_model':'model_base'})
        got=grid[grid.scenario=='retail_dated'].rename(columns={'model':'model_base'})
        ck=got.merge(old[['h','L','theta','model_base','n','n_selected','mean_g','mean_ci_lo','mean_ci_hi']],on=['h','L','theta','model_base'],suffixes=('','_source'),validate='one_to_one')
        for k in ['n','n_selected','mean_g']:ck[k+'_error']=ck[k]-ck[k+'_source']
        ck['gross_lo_error']=ck.mean_g_lo-ck.mean_ci_lo;ck['gross_hi_error']=ck.mean_g_hi-ck.mean_ci_hi
        ck['passed']=(ck.n_error==0)&(ck.n_selected_error==0)&np.isclose(ck.mean_g,ck.mean_g_source,atol=1e-9,rtol=0,equal_nan=True)&np.isclose(ck.mean_g_lo,ck.mean_ci_lo,atol=1e-9,rtol=0,equal_nan=True)&np.isclose(ck.mean_g_hi,ck.mean_ci_hi,atol=1e-9,rtol=0,equal_nan=True)
        write(ck,'summary_reconciliation.csv',out);assert len(ck)==96 and ck.passed.all()
        oldm=pd.read_csv(BASE/'results/2026-12-05_delay23_monthly/tables/monthly_returns.csv',dtype={'theta':str})
        mc=pd.DataFrame(monthly).merge(oldm[['month','h','model','theta','n','mean_g']],on=['month','h','model','theta'],suffixes=('','_source'),validate='one_to_one')
        mc['n_error']=mc.n-mc.n_source;mc['mean_error']=mc.mean_g-mc.mean_g_source;mc['passed']=(mc.n_error==0)&(mc.mean_error.abs().fillna(0)<1e-9);write(mc,'monthly_reconciliation.csv',out);assert len(mc)==960 and mc.passed.all()
    manifest=list({r['path']:r for r in manifest}.values())
    for r in manifest:r.update(sha_after=sha(r['path']),unchanged=sha(r['path'])==r['sha_before'])
    assert all(r['unchanged'] for r in manifest);write(manifest,'input_hashes.csv',out)
    (out/'input_manifest.txt').write_text('\n'.join(r['path'] for r in manifest)+'\n')
    positive=allrows[allrows.mean_net>0]
    if not args.pilot and months==MONTHS:
        delayed=positive[positive.L>0]
        assert len(delayed) and int(delayed.n.max())==85, 'Full delayed positive-net grid must have maximum count 85'
        assert not ((allrows.L>0)&(allrows.n>=1000)&(allrows.mean_net>0)).any()
    totals=dict(months=len(months),events_h1=int((df.h==1).sum()),grid_rows=len(grid),window_rows=len(win),segment_rows=len(seg),year_rows=len(year),positive_all_rows=len(positive),positive_main_rows=int((grid.mean_net>0).sum()),positive_window_rows=int((win.mean_net>0).sum()),negative_upper_main_rows=int(grid.net_upper_below_zero.sum()),identity_max_error=float(allrows.identity_error.abs().max()),elapsed_seconds=time.time()-start,job=os.environ.get('SLURM_JOB_ID'))
    write([totals],'acceptance_totals.csv',out);(out/'runtime.json').write_text(json.dumps(totals,indent=2));print(json.dumps(totals),flush=True)

if __name__=='__main__':main()
