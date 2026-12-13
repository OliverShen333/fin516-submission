# Resolve all research paths through the public package configuration.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / 'config.py').is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
_fin_sys.path.insert(0, str(_fin_package.parent))
"""Parallel part: one indicator, no repeated prediction-file reads."""
import sys
from replication.code.monthly_v10.common import *

def main(idx,tag=''):
    started=time.perf_counter();cell=CELLS[idx];source=PART/(tag or 'months');dest=PART/(tag+'_stats' if tag else 'stats');dest.mkdir(parents=True,exist_ok=True)
    paths=sorted(source.glob('*_daily.parquet'));available_months=[p.name[:7] for p in paths]
    df=pd.concat([pd.read_parquet(p) for p in paths],ignore_index=True)
    for k,v in cell.items():df=df.loc[df[k]==v]
    df=df.sort_values('day');monthly=[];full=[];periods=[];trends=[];h=cell['horizon']
    for m in available_months:
        ss=df.loc[df.month==m]
        a=ss[['n','sse','l0_sse']].to_numpy(float);full.append(dict(month=m,**cell,**summary(a,h,3)))
    for p in PERIODS:
        sub=df.loc[periodmask(df.day,p)];a=sub[['n','sse','l0_sse']].to_numpy(float)
        periods.append(dict(period=p,**cell,**summary(a,h,7)))
        for m in available_months:
            left,right=PERIODS[p];month_end=str((pd.Period(m,freq='M')+1).start_time.date())
            if not (m+'-01'<right and month_end>left):continue
            ss=sub.loc[sub.month==m]
            a=ss[['n','sse','l0_sse']].to_numpy(float)
            monthly.append(dict(month=m,period=p,**cell,**summary(a,h,3)))
    mon=pd.DataFrame(monthly);per=pd.DataFrame(periods);c1=[];outliers=[]
    for p in PERIODS:
        ss=mon.loc[mon.period==p];valid=ss.loc[(~ss.small_sample)&np.isfinite(ss.r2)&np.isfinite(ss.ci_lo)&np.isfinite(ss.ci_hi)]
        point=per.loc[per.period==p,'r2'].iloc[0];covered=valid.ci_lo.le(point)&valid.ci_hi.ge(point);rate=covered.mean()
        label=('broad monthly consistency' if rate>=.9 else 'some months depart' if rate>=.7 else 'monthly inconsistency') if len(valid) else 'undetermined'
        c1.append(dict(period=p,**cell,months_total=len(ss),months_eligible=len(valid),months_excluded=len(ss)-len(valid),months_covered=int(covered.sum()),coverage=rate,period_r2=point,verdict=label,fee_window=p=='P1',formal_c1=p in ['P0','P2a','P2b','P2c']))
        for row in valid.loc[~covered].to_dict('records'):outliers.append(dict(**row,period_r2=point,formal_c1=p in ['P0','P2a','P2b','P2c'],annotation='unattributed'))
    for p in ['P0','P2']:
        ss=mon.loc[mon.period==p];ssv=ss.loc[(~ss.small_sample)&np.isfinite(ss.r2)];x=monthnum(ssv.month);y=ssv.r2.to_numpy();w=ssv.n.to_numpy(float)
        if len(ssv)>=2:
            point=float(slope(x,y,w));rng=np.random.default_rng(20261202+10*h);ids=rng.integers(0,len(x),size=(REPS,len(x)));b=slope(x[ids],y[ids],w[ids]);lo,hi=np.nanquantile(b,[.025,.975])
            label='trend detected' if lo>0 or hi<0 else 'no trend detected'
        else:point=lo=hi=np.nan;label='undetermined'
        trends.append(dict(period=p,**cell,months_total=len(ss),months_eligible=len(ssv),months_excluded=len(ss)-len(ssv),slope_per_month=point,ci_lo=lo,ci_hi=hi,verdict=label))
    for name,data in [('monthly',monthly),('full',full),('period',periods),('c1',c1),('c2',trends)]:put(data,dest/f'{idx:02d}_{name}.csv')
    put(pd.DataFrame(outliers,columns=list(mon.columns)+['period_r2','formal_c1','annotation']),dest/f'{idx:02d}_c4.csv')
    js(dict(cell=cell,total_s=time.perf_counter()-started,peak_rss_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),dest/f'{idx:02d}_timing.json')
    print('stats complete',idx,time.perf_counter()-started,flush=True)
if __name__=='__main__':main(int(sys.argv[1]),sys.argv[2] if len(sys.argv)>2 else '')
