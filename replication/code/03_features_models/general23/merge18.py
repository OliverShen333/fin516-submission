"""Merge per-task outputs to results/tables; derive stability classes and gross-return-space tables."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import glob,json,sys,os
import numpy as np,pandas as pd
from pathlib import Path
B=Path(_fin_config.resolve('data', 'derived/signal_dataset_v1'))/os.environ.get('V18_DIR','wf_v23_general23')
RES=Path(_fin_config.resolve('repo', 'results/2026-12-05_general23'));T=Path(os.environ['V18_TABLES']) if os.environ.get('V18_TABLES') else RES/'tables';T.mkdir(exist_ok=True,parents=True)
def cat(pattern,**kw):
    fs=sorted(glob.glob(str(B/pattern)),key=lambda s:(len(s),s))
    if pattern=='metrics/period/[0-9]*.csv':fs=[f for f in fs if Path(f).stem.isdigit()]
    return pd.concat([pd.read_csv(f,**kw) for f in fs],ignore_index=True)
def put(df,name):
    p=T/name
    temporary=p.with_name('.'+p.name+'.tmp')
    df.to_csv(temporary,index=False,compression='gzip' if p.name.endswith('.gz') else None)
    temporary.replace(p);print(name,len(df))
def stability(m):
    s=m[(m.metric.isin(['ic','rank_ic']))&(~m.small_sample)&(m.period.isin(['P0','P1','P2a','P2b','P2c']))].copy()
    keys=['period','horizon','leg','scale','model','subset','axis','bin','metric'];rows=[]
    s['mi']=s.month.map(lambda x:int(x[:4])*12+int(x[5:7])-1)
    for k,g in s.groupby(keys):
        g=g.sort_values('mi');v=g.value.to_numpy();mi=g.mi.to_numpy()
        if len(v)<2:rows.append(dict(zip(keys,k),months=len(v)));continue
        sd=v.std(ddof=1);mu=v.mean();inband=float(np.mean(np.abs(v-mu)<=.05));adj=np.abs(np.diff(v))[np.diff(mi)==1];mx=float(adj.max()) if len(adj) else np.nan
        slope=np.polyfit(mi,v,1)[0] if len(v)>=2 else np.nan;drift=abs(slope*len(v))>.05
        if sd>.08 or (len(adj) and mx>.15):cls='volatile'
        elif sd<=.04 and inband>=.8 and not (len(adj) and mx>.10):cls='steady'
        elif sd<=.08:cls='moderate'
        else:cls='volatile'
        rows.append(dict(zip(keys,k),months=len(v),mean=mu,std=sd,share_within_005=inband,max_adjacent_jump=mx,slope_x_months=slope*len(v),drift=bool(drift),grade='reported separately' if k[0]=='P1' else cls))
    return pd.DataFrame(rows)
def main():
    mm=cat('metrics/monthly/[0-9]*[0-9].csv');pm=cat('metrics/period/[0-9]*.csv')
    mm=mm[mm.metric.notna()];pm=pm[pm.metric.notna()]
    put(mm,'monthly_metrics.csv');put(pm,'period_metrics.csv')
    dm=cat('metrics/monthly/*_details.csv');dp=cat('metrics/period/*_details.csv');put(dm,'monthly_details.csv');put(dp,'period_details.csv')
    put(cat('trials/*.csv'),'tree_trials.csv');put(cat('coef/*.csv'),'coef.csv.gz');put(cat('diag/*.csv'),'fit_diag.csv');put(cat('importance/*.csv'),'importance_raw.csv.gz')
    put(cat('leakage/*.csv'),'leakage.csv');put(cat('symmetry/*.csv'),'symmetry.csv')
    put(cat('cont/jump_*.csv'),'jump.csv');put(cat('cont/curve_*.csv'),'curve_fine.csv');put(cat('cont/event_vs_grid_*.csv'),'event_vs_grid.csv')
    put(cat('comparison/*.csv'),'versus_v18.csv')
    put(cat('drivers/*.csv.gz'),'driver_metrics.csv.gz')
    put(pm,'period_metrics.csv.gz');put(mm,'monthly_metrics.csv.gz')
    put(dp,'period_details.csv.gz');put(dm,'monthly_details.csv.gz')
    put(stability(mm),'stability.csv')
    tm=pd.DataFrame([json.loads(open(f).read()) for f in sorted(glob.glob(str(B/'timing/*.json')))]);put(tm.drop(columns=['input_months']),'timing.csv')
if __name__=='__main__':main()
