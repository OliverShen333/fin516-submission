# Resolve all research paths through the public package configuration.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / 'config.py').is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
_fin_sys.path.insert(0, str(_fin_package.parent))
"""Monthly extraction or period parts. No model fitting; all compute via Slurm."""
import sys
import pyarrow as pa
from replication.code.ic_v11.common import *

def cells(df,h,p,m=None,driver=None,do_boot=True):
    rows=[];stats=[];details=[]
    for d in ([driver] if driver else DRIVERS):
        for b in DBINS:
            for r in ROLES:
                for scale in SCALES:
                    meta=dict(period=p,horizon=h,driver=d,D_bin=b,role=r,scale=scale)
                    if m:meta['month']=m
                    a,flags=daily(*select(df,d,b,r,scale));meta.update(flags)
                    if do_boot:
                        rr,dd=summarize(a,h,3 if m else 7,meta);rows.extend(rr);details.append(dd)
                    for k,v in meta.items():a[k]=v
                    stats.append(a)
    return rows,details,pd.concat(stats,ignore_index=True)

def month(idx,tag='months',only_h=None):
    start=time.perf_counter();m=MONTHS[idx];audits=[];rows=[];details=[];ds=[]
    for h in ([only_h] if only_h else [1,5]):
        df=readmonth(m,h,audits)
        for p in PERIODS:
            ss=df.loc[pmask(df.day,p)]
            if not len(ss):continue
            rr,dd,aa=cells(ss,h,p,m);rows+=rr;details+=dd;ds.append(aa)
    dest=PART/tag
    put(rows,dest/f'{m}_metrics.csv');put(details,dest/f'{m}_details.csv');put(pd.concat(ds,ignore_index=True),dest/f'{m}_daily.parquet')
    js(dict(timing_s=time.perf_counter()-start,peak_rss_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,cpus=os.environ.get('SLURM_CPUS_PER_TASK'),merge_audit=audits),dest/f'{m}_audit.json')
    print(m,time.perf_counter()-start,flush=True)

def period(idx):
    start=time.perf_counter();h=[1,5][idx//18];p=list(PERIODS)[(idx%18)//3];driver=DRIVERS[idx%3];audits=[]
    months=[m for m in MONTHS if (m+'-01')<PERIODS[p][1] and m>=PERIODS[p][0][:7]]
    df=pd.concat([readmonth(m,h,audits) for m in months],ignore_index=True);df=df.loc[pmask(df.day,p)]
    rr,dd,aa=cells(df,h,p,driver=driver)
    dest=PART/'periods';name=f'{p}_h{h}_{driver}'
    put(rr,dest/f'{name}_metrics.csv');put(dd,dest/f'{name}_details.csv');put(aa,dest/f'{name}_daily.parquet')
    # The old regime table pools physical legs including balanced events. Keep a
    # separate audit population, never mix it into leader/follower tables.
    if driver=='combined':
        physical=[]
        for population in ['all_including_balanced','combined_excluding_balanced']:
            pop=df if population=='all_including_balanced' else df.loc[df.driver!='balanced']
            for leg in ['cs','cp']:
                for scale in SCALES:
                    t=f'Y_{leg}_{scale}';a,flags=daily(pop.day.to_numpy(),pop[t+'_actual'].to_numpy(),pop[t+'_FULL1s'].to_numpy(),pop[t+'_L0'].to_numpy())
                    rr,detail=summarize(a,h,7,dict(period=p,horizon=h,target=t,role=leg,driver=population,D_bin='all',scale=scale,**flags))
                    physical.append(detail)
        put(physical,dest/f'{name}_physical_audit.csv')
    js(dict(timing_s=time.perf_counter()-start,peak_rss_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,merge_audit=audits),dest/f'{name}_audit.json')
    print(name,time.perf_counter()-start,flush=True)

if __name__=='__main__':
    pa.set_cpu_count(int(os.environ.get('SLURM_CPUS_PER_TASK','2')))
    if sys.argv[2]=='%a':sys.argv[2]=os.environ['SLURM_ARRAY_TASK_ID']
    if sys.argv[1]=='month':month(int(sys.argv[2]),sys.argv[3] if len(sys.argv)>3 else 'months',int(sys.argv[4]) if len(sys.argv)>4 else None)
    else:period(int(sys.argv[2]))
