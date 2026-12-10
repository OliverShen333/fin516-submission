"""Isolated parameter sensitivity pipeline. No existing outputs are written."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import sys, json, os, time, resource, ast
from pathlib import Path
import numpy as np
import pandas as pd
from numba import njit
from pilot import BASE, ROOT, OUT, RES, B, EPS, load

MONTHS=pd.period_range('2020-01','2026-11',freq='M').astype(str).tolist()
VARIANTS={'base':(4.,2.,10.,2.),'A':(3.,1.5,10.,2.),'B':(5.,2.5,10.,2.),'C':(4.,2.,5.,2.),'D':(4.,2.,20.,2.),'E':(4.,2.,10.,1.),'F':(4.,2.,10.,5.)}

def variant_root(variant):
    return OUT/(variant+'_fixed_band2' if variant in ['A','B'] else variant)

def primitives(variant):
    trigger,close,center,scale=VARIANTS[variant]
    source=(BASE/'legacy/scripts/stage2_rms_full.py').read_text()
    tree=ast.parse(source);ns=dict(np=np,njit=njit,EPS=EPS)
    for node in tree.body:
        if isinstance(node,ast.FunctionDef) and node.name in ['feature_engine','catalogue_step']:
            s=ast.get_source_segment(source,node)
            if node.name=='feature_engine':s=s.replace('2.**(-.1)',f'2.**(-1/{center!r})').replace('2.**(-.5)',f'2.**(-1/{scale!r})')
            else:s=s.replace('2*state[4]',f'{close!r}*state[4]').replace('abs(z)>=4',f'abs(z)>={trigger!r}')
            exec('@njit\n'+s,ns)
    return ns['feature_engine'],ns['catalogue_step']

def quota():
    import subprocess
    used=int(subprocess.check_output(['du','-sx','-B1',_fin_config.resolve('user', '')]).split()[0])
    assert used<=9*1024**3,f'HOME ABOVE 9GiB: {used}; stop and ask'
    return used

def dataset(variant):
    if variant!='base':
        gate=pd.read_csv(RES/'tables/baseline_ic_parity.csv')
        assert len(gate)==8 and gate.passed.all(),'Baseline IC gate has not passed'
        assert json.loads((RES/'cost_estimate.json').read_text())['within_budget'],'Cost gate has not passed'
    quota();begin=time.time();eng,cat=primitives(variant);trigger,close,_,_=VARIANTS[variant]
    dest=variant_root(variant);dest.mkdir(exist_ok=True);(dest/'events').mkdir(exist_ok=True)
    state=np.array([0.,0.,0.,0.,0.,0.,0.,0.,0.,-1.]);anchor=None;prev=None;checks=[]
    funding=pd.read_parquet(ROOT/'derived/stage3_funding_v1/funding.parquet')
    funding=pd.concat([funding,pd.read_parquet(ROOT/'derived/signal_dataset_v1/ext2026/funding_ext2026.parquet')]).drop_duplicates('calc_time').sort_values('calc_time')
    ft=funding.calc_time.to_numpy();fb=funding.funding_bps.to_numpy()
    for mo in MONTHS:
        t0=time.time();clock,b,age,pad,n=load(mo);mu,sigma,_,eligible,_,reset,_=eng(b,age)
        prices=pd.read_parquet(ROOT/'derived/stage2_rms_full_v1/features'/f'{mo}.parquet',columns=['clock','spot','perp'])
        d=prices.copy();d['basis']=b[pad:];d['mu']=mu[pad:];d['sigma']=sigma[pad:];d['eligible']=eligible[pad:];d['reset']=reset[pad:]
        rows,state,*_=cat(d.clock.to_numpy(),d.basis.to_numpy(),d.mu.to_numpy(),d.sigma.to_numpy(),d.eligible.to_numpy(),d.reset.to_numpy(),d.spot.to_numpy(),d.perp.to_numpy(),state)
        starts=sorted(set(int(x[0]) for x in rows if x[0]>=clock[pad])|({int(state[2])} if state[0] and state[2]>=clock[pad] else set()))
        ix=np.searchsorted(d.clock,starts);e=d.iloc[ix][['clock','spot','perp','basis','mu','sigma']].reset_index(drop=True)
        e.columns=['start','spot0','perp0','basis0','mu0','sigma0'];e['sign']=np.where(e.basis0-e.mu0>0,1,-1);e['D']=abs(e.basis0-e.mu0);e['log_D']=np.log(e.D);e['log_sigma0']=np.log(e.sigma0)
        e['event_id']=['rms2_'+str(t) for t in starts];e['month']=mo;e['day']=pd.to_datetime(e.start-1,unit='s',utc=True).dt.strftime('%Y-%m-%d')
        normal=d.eligible.to_numpy()&(abs(d.basis-d.mu).to_numpy()<=2*d.sigma.to_numpy());lastreset=np.maximum.accumulate(np.where(d.reset,np.arange(n),-1));a=np.r_[-1,np.maximum.accumulate(np.where(normal,np.arange(n),-1))[:-1]][ix]
        local=(a>=0)&(a>=lastreset[ix]);carry=(a<0)&(lastreset[ix]<0)&(anchor is not None);safe=a.clip(0)
        av={col:np.where(local,d[col].to_numpy()[safe],anchor[col] if anchor is not None else np.nan) for col in ['clock','spot','perp']}
        for col in av:av[col]=np.where(local|carry,av[col],np.nan)
        e['formation_seconds']=e.start-av['clock'];e['spot_push_bps']=-e.sign*1e4*np.log(e.spot0/av['spot']);e['perp_push_bps']=e.sign*1e4*np.log(e.perp0/av['perp'])
        ws=e.spot_push_bps.clip(lower=0);wp=e.perp_push_bps.clip(lower=0);den=ws+wp;e['q']=np.where(den>0,ws/den.where(den>0,1),np.nan)
        e['driver']=np.select([e.q>=2/3,e.q<=1/3],['spot_dominant','perp_dominant'],default='balanced')
        z=np.flatnonzero(normal&(np.arange(n)>=lastreset[-1]))
        if len(z):anchor=d.iloc[z[-1]][['clock','spot','perp']].to_dict()
        elif d.reset.any():anchor=None
        # Prices do not depend on event parameters. Include adjacent months only for endpoints.
        dd=pd.concat(([prev] if prev is not None else [])+[prices],ignore_index=True)
        k=MONTHS.index(mo)
        if k+1<len(MONTHS):dd=pd.concat([dd,pd.read_parquet(ROOT/'derived/stage2_rms_full_v1/features'/f'{MONTHS[k+1]}.parquet',columns=['clock','spot','perp']).head(5)],ignore_index=True)
        loc=np.searchsorted(dd.clock,e.start);lp=np.log(dd[['spot','perp']].to_numpy())*1e4;grid=np.arange(len(dd))[:,None];last=np.maximum.accumulate(np.where(np.isfinite(lp),grid,-1),axis=0);filled=lp[last.clip(0),np.arange(2)];filled[last<0]=np.nan
        for h in [1,5]:
            pos=loc[:,None]+np.arange(-5,2)[None,:]*h;inside=(pos>=0)&(pos<len(dd));safe=pos.clip(0,len(dd)-1);source=last[safe];ages=safe[:,:,None]-source;available=inside[:,:,None]&(source>=0);vals=np.where(available,filled[safe],np.nan);rets=np.diff(vals,axis=1)
            e[f'hist_ok_h{h}']=(available[:,:5]&(ages[:,:5]<=5)).all((1,2))
            for j,leg in enumerate('sp'):
                for lag in range(1,6):e[f'{leg}{lag}_h{h}']=rets[:,5-lag,j]
                e[f'y{leg}_h{h}']=rets[:,5,j]
        prev=prices.tail(320).copy()
        t=e.start.to_numpy()*1000;ii=np.searchsorted(ft+60000,t,side='right')-1;safe=ii.clip(0);valid=(ii>=0)&((t-ft[safe])<=28860000)
        e['funding_valid']=valid;e['funding_bps']=np.where(valid,fb[safe],np.nan);e['to_settlement_s']=((np.floor(t/28800000)+1)*28800000-t)/1000
        if variant=='base':
            ref=pd.read_parquet(ROOT/'derived/signal_dataset_v1'/('dev' if mo<'2025' else 'lockbox_'+mo[:4])/f'{mo}.parquet').sort_values('start').reset_index(drop=True)
            ids=np.array_equal(e.event_id,ref.event_id);checks.append(dict(month=mo,field='event_id_set',n=len(e),max_abs_error=0 if ids else np.nan,passed=ids))
            if ids:
                lagpath=ROOT/'derived/signal_dataset_v1'/('lags_v4/K5' if mo<'2026' else 'wf_v30_oos2026/lags/K5')/f'{mo}.parquet'
                lagref=pd.read_parquet(lagpath).set_index('event_id').loc[e.event_id]
                for c in ['D','sigma0','q','spot_push_bps','perp_push_bps','formation_seconds','funding_bps','to_settlement_s']+[f'{a}{j}_h1' for a in 'sp' for j in range(1,6)]+['ys_h5','yp_h5']:
                    x=e[c].to_numpy();y=(lagref if c.endswith(('_h1','_h5')) else ref)[c].to_numpy();err=float(np.nanmax(abs(x-y),initial=0));checks.append(dict(month=mo,field=c,n=len(e),max_abs_error=err,passed=bool(np.array_equal(np.isnan(x),np.isnan(y)) and err<=1e-9)))
                for c in ['driver','funding_valid','hist_ok_h1']:
                    y=(lagref if c=='hist_ok_h1' else ref)[c].to_numpy();ok=np.array_equal(e[c],y);checks.append(dict(month=mo,field=c,n=len(e),max_abs_error=int(np.sum(e[c]!=y)),passed=ok))
                if mo=='2020-01':
                    from models import features, c as original
                    rr=ref[original.RAW].copy()
                    for col in lagref.columns:
                        if col not in rr:rr[col]=lagref[col].to_numpy()
                    xx=features(e);yy=original.build(rr,False,1)[original.FULL]
                    for col in original.FULL:
                        x=xx[col].to_numpy();y=yy[col].to_numpy();err=float(np.nanmax(abs(x-y),initial=0))
                        checks.append(dict(month=mo,field='X23.'+col,n=len(e),max_abs_error=err,passed=bool(np.array_equal(np.isnan(x),np.isnan(y)) and err<=1e-9)))
            pd.DataFrame(checks).to_csv(RES/'tables/baseline_catalogue_parity.csv',index=False,float_format='%.17g')
            if not all(r['passed'] for r in checks):raise RuntimeError(f'BASELINE PARITY FAILED {mo}: stop and ask coordinator')
        path=dest/'events'/f'{mo}.parquet'
        if path.exists():assert pd.read_parquet(path).equals(e),'Refusing to overwrite differing prior output'
        else:e.to_parquet(path,index=False)
        print('DATASET',variant,mo,len(e),round(time.time()-t0,2),flush=True)
    (dest/'dataset_timing.json').write_text(json.dumps(dict(seconds=time.time()-begin,maxrss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,bytes=sum(p.stat().st_size for p in (dest/'events').glob('*.parquet')),job=os.environ['SLURM_JOB_ID'],home_bytes=quota())))

if __name__=='__main__':
    assert os.environ.get('SLURM_JOB_ID')
    variant=list(VARIANTS)[1+int(os.environ['SLURM_ARRAY_TASK_ID'])] if sys.argv[1] in ['variants','corrected_thresholds'] else sys.argv[1]
    if sys.argv[1]=='corrected_thresholds':assert variant in ['A','B']
    dataset(variant)
