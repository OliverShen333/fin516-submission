"""Monthly and period metrics for all models; grid5 and event sets evaluated separately. Bootstrap: day blocks (month 3d, period 7d), 9999 reps, seed 20261204+10h+400."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import sys,os,time,resource,json
import numpy as np,pandas as pd
import metric_kernel as mk
from pathlib import Path
OUT=Path(_fin_config.resolve('data', 'derived/signal_dataset_v1'))/os.environ.get('V18_OUT','wf_v25_gmlp23'.join(['','']) )
OUT=Path(_fin_config.resolve('data', 'derived/signal_dataset_v1'))/os.environ.get('V18_DIR','wf_v25_gmlp23')
PART=OUT/'metrics'
VAL=os.environ['V18_MONTHS'].split(',') if os.environ.get('V18_MONTHS') else [f'{y}-{m:02d}' for y in range(2021,2026) for m in range(1,13)]
PERIODS={'P0':('2021-01-01','2022-07-08'),'P1':('2022-07-08','2023-03-22'),'P2a':('2023-03-22','2024-01-01'),'P2b':('2024-01-01','2025-01-01'),'P2c':('2025-01-01','2026-01-01')}
COARSE=[0,1,2,3,4,6,np.inf];FINE=[3,3.5,4,4.5,5,6,np.inf]
def lab(a,b):return f'[{a:g},{"inf" if np.isinf(b) else format(b,"g")})'
CL=[lab(COARSE[i],COARSE[i+1]) for i in range(6)];FL=[lab(FINE[i],FINE[i+1]) for i in range(6)]
REPAIR=['M1'];RAW=['M2']
COMB=[(h,a,s,m) for h in [1,5] for a in ['cs','cp','rs','rp'] for s in ['bps','norm'] for m in (REPAIR if a in('cs','cp') else RAW) if m!='M2' or h==5]
mk.METRICS+=['top_mean_bp']
_old=mk.values
def values(s):return np.concatenate([_old(s),mk.div(s[...,13],s[...,14])[...,None]],axis=-1)
mk.values=values
def groups(p):
    z=np.abs(p.z.to_numpy());grid=p.grid5.to_numpy(bool);event=p.event.to_numpy(bool)
    for sub,base in [('grid5',grid),('event',event)]:
        yield sub,'all','ALL',base
        for i in range(6):yield sub,'zc',CL[i],base&(z>=COARSE[i])&(z<COARSE[i+1])
        for i in range(6):yield sub,'zf',FL[i],base&(z>=FINE[i])&(z<FINE[i+1])
def daily(day,y,x,l0,bp):
    d,flags=mk.daily(day,y,x,l0)
    if not len(d):return d,flags
    q=pd.qcut(pd.Series(x),5,labels=False,duplicates='drop').to_numpy();good=q[np.isfinite(q)]
    hi=q==good.max() if len(good) else np.zeros(len(q),bool);lo=q==good.min() if len(good) else np.zeros(len(q),bool)
    days,idx=np.unique(day,return_inverse=True)
    d['hy']=np.bincount(idx,weights=bp*hi,minlength=len(days));d['ly']=np.bincount(idx,weights=bp*lo,minlength=len(days))
    return d,flags
def cell(p,h,a,s,m,scope,month,period,mask,subset,axis,bin_,ndays):
    key=f'h{h}_{a}_{s}';bpkey=f'h{h}_{a}_bps_y'
    meta=dict(scope=scope,month=month,period=period,horizon=h,leg=a,scale=s,model=m,subset=subset,axis=axis,bin=bin_)
    if mask.sum()==0:return [],dict(**meta,n=0,days_total=ndays)
    y=p.loc[mask,key+'_y'].to_numpy();x=p.loc[mask,f'{key}_{m}'].to_numpy();l0=p.loc[mask,f'{key}_{m}0'].to_numpy();bp=p.loc[mask,bpkey].to_numpy(float)
    d,flags=daily(p.loc[mask,'day'].to_numpy(),y,x,l0,bp)
    rows,detail=mk.summarize(d,h,3 if scope=='monthly' else 7,meta)
    detail['top_n']=int(d.hn.sum());detail['bottom_n']=int(d.ln.sum());detail.update(flags);detail['days_total']=ndays;detail['days_with_rows']=len(d);detail['top_mean_bp']=float(mk.div(d.hy.sum(),d.hn.sum()));detail['sum_y2']=float(np.square(y.astype(float)).sum())
    for r in rows:
        r.update(flags);r['unit']='bp' if r['metric'] in ['quintile_spread','top_mean_bp'] else 'dimensionless'
    return rows,detail
def read(m,cols=None):
    assert m in VAL
    return pd.read_parquet(OUT/os.environ.get('GM_PRED_SUBDIR','preds')/f'{m}.parquet',columns=cols)
def put(rows,path):
    path.parent.mkdir(parents=True,exist_ok=True);assert not path.exists(),path;pd.DataFrame(rows).to_csv(path,index=False)
def month(k):
    t0=time.perf_counter();mo=VAL[k];p=read(mo);rows=[];details=[]
    for period,(l,r) in PERIODS.items():
        pm=((p.day>=l)&(p.day<r)).to_numpy()
        if not pm.any():continue
        q=p.loc[pm].reset_index(drop=True);nd=q.day.nunique()
        for h,a,s,m in COMB:
            if f'h{h}_{a}_{s}_{m}' not in q:continue
            for sub,ax,bn,mask in groups(q):
                rr,dd=cell(q,h,a,s,m,'monthly',mo,period,mask,sub,ax,bn,nd);rows+=rr;details.append(dd)
    put(rows,PART/'monthly'/f'{mo}.csv');put(details,PART/'monthly'/f'{mo}_details.csv')
    print('MONTH',mo,len(rows),round(time.perf_counter()-t0,1),flush=True)
def period(k):
    t0=time.perf_counter();h,a,s,m=COMB[k];key=f'h{h}_{a}_{s}'
    cols=list(dict.fromkeys(['day','grid5','event','z',key+'_y',f'{key}_{m}',f'{key}_{m}0',f'h{h}_{a}_bps_y']))
    rows=[];details=[]
    for period_,(l,r) in {'ALL':('2021-01-01','2026-01-01'),**PERIODS}.items():
        mos=[mo for mo in VAL if mo>=l[:7] and mo<=r[:7]]
        if not mos:continue
        p=pd.concat([read(mo,cols) for mo in mos],ignore_index=True);p=p.loc[(p.day>=l)&(p.day<r)].reset_index(drop=True);nd=p.day.nunique()
        for sub,ax,bn,mask in groups(p):
            rr,dd=cell(p,h,a,s,m,'period','',period_,mask,sub,ax,bn,nd);rows+=rr;details.append(dd)
        del p
    put(rows,PART/'period'/f'{k}.csv');put(details,PART/'period'/f'{k}_details.csv')
    print('PERIOD',k,(h,a,s,m),len(rows),round(time.perf_counter()-t0,1),flush=True)
if __name__=='__main__':
    mode=sys.argv[1];k=int(sys.argv[2]) if len(sys.argv)>2 else int(os.environ['SLURM_ARRAY_TASK_ID'])
    globals()[mode](k)
