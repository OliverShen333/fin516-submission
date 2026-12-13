# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import sys
import pyarrow as pa
from common import *
def month(idx,tag='months',pilot=False):
 t=time.perf_counter();m=MONTHS[idx];d,audit=readmonth(m);rows=[];ds=[];counts=[]
 if pilot:d=d.loc[d.day.eq(d.day.min())].copy()
 for drv in ['spot_dominant','perp_dominant','balanced']:
  counts.append(dict(month=m,driver=drv,n=int(d.driver.eq(drv).sum())))
 for h in HORIZONS:
  for drv in DRIVERS:
   for db in DBINS:
    a=daily(select(d,drv,db),h)
    meta=dict(month=m,horizon=h,driver=drv,D_bin=db)
    for k,v in meta.items():a[k]=v
    ds.append(a)
    for p in PERIODS:
     q=a.loc[pmask(a.day,p)]
     if len(q):rows.append(summarize(q,h,3,dict(**meta,period=p)))
 dest=PART/tag;dest.mkdir(parents=True,exist_ok=True)
 put(rows,dest/f'{m}_monthly.csv');put(pd.concat(ds,ignore_index=True),dest/f'{m}_daily.parquet');put(counts,dest/f'{m}_counts.csv')
 audit.update(timing_s=time.perf_counter()-t,peak_rss_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,pilot=pilot)
 js(audit,dest/f'{m}_audit.json');print(json.dumps(audit),flush=True)
def period(idx):
 h=HORIZONS[idx//15];p=list(PERIODS)[(idx%15)//3];drv=DRIVERS[idx%3];t=time.perf_counter()
 months=[m for m in MONTHS if m>=PERIODS[p][0][:7] and m+'-01'<PERIODS[p][1]]
 data=pd.concat([pd.read_parquet(PART/'months'/f'{m}_daily.parquet') for m in months],ignore_index=True)
 data=data.loc[data.horizon.eq(h)&data.driver.eq(drv)&pmask(data.day,p)]
 rows=[]
 for db in DBINS:
  a=data.loc[data.D_bin.eq(db)].sort_values('day');assert not a.day.duplicated().any()
  rows.append(summarize(a,h,7,dict(period=p,horizon=h,driver=drv,D_bin=db)))
 dest=PART/'periods';dest.mkdir(parents=True, exist_ok=True);put(rows,dest/f'{p}_h{h}_{drv}.csv');print(p,h,drv,time.perf_counter()-t,flush=True)
if __name__=='__main__':
 pa.set_cpu_count(2);idx=int(os.environ['SLURM_ARRAY_TASK_ID']) if sys.argv[2]=='%a' else int(sys.argv[2])
 if sys.argv[1]=='month':month(idx)
 elif sys.argv[1]=='pilot':month(idx,'pilot',True)
 else:period(idx)
