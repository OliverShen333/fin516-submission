# Resolve all research paths through the public package configuration.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / 'config.py').is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
_fin_sys.path.insert(0, str(_fin_package.parent))
from replication.code.driver_v8.atomic import atomic_csv, atomic_parquet
_fin_sys.path.insert(0, str(_fin_package.parent))
"""Read Slurm accounting and preserve job runtime versus queue time."""
import io,json,subprocess
from pathlib import Path
import pandas as pd
OUT=Path(_fin_config.resolve('repo', 'results/2026-12-02_driver_asymmetry'))
jobs=json.loads((OUT/'qc/job_ids.json').read_text())
raw=subprocess.check_output(['sacct','-n','-P','-j',','.join(map(str,jobs.values())),'--format=JobID,JobIDRaw,State,Submit,Start,End,ElapsedRaw,AllocCPUS,TotalCPU,MaxRSS'],text=True)
(OUT/'qc/sacct_raw.txt').write_text(raw)
z=pd.read_csv(io.StringIO(raw),sep='|',header=None,names=['job_id','raw_id','state','submit','start','end','run_s','cpus','total_cpu','max_rss','unused'])
steps=z[z.job_id.str.endswith('.batch')].copy();steps['parent']=steps.job_id.str.replace('.batch','',regex=False)
main=z[~z.job_id.str.contains('.',regex=False)].copy()
main=main.merge(steps[['parent','max_rss']],left_on='job_id',right_on='parent',how='left',suffixes=('','_batch'))
for c in ['submit','start','end']:main[c]=pd.to_datetime(main[c],errors='coerce')
main['queue_s']=(main.start-main.submit).dt.total_seconds()
main['phase']=main.job_id.map(lambda s:next((k for k,v in jobs.items() if s==str(v) or s.startswith(str(v)+'_')),'other'))
atomic_csv(main, OUT/'qc/slurm_accounting.csv',index=False)
events=[]
for r in main.itertuples():
    if pd.notna(r.start) and pd.notna(r.end):events.extend([(r.start,1),(r.end,-1)])
active=peak=0
for _,delta in sorted(events):active+=delta;peak=max(peak,active)
summary=main.groupby('phase').agg(tasks=('job_id','size'),runtime_min_s=('run_s','min'),runtime_max_s=('run_s','max'),runtime_sum_s=('run_s','sum'),queue_min_s=('queue_s','min'),queue_max_s=('queue_s','max'),queue_sum_s=('queue_s','sum'))
atomic_csv(summary, OUT/'qc/slurm_phase_summary.csv')
(OUT/'qc/timing_summary.json').write_text(json.dumps(dict(peak_pipeline_concurrency=peak,pipeline_wall_s=(main.end.max()-main.submit.min()).total_seconds(),tasks=int(len(main)),runtime_sum_s=float(main.run_s.sum()),queue_sum_s=float(main.queue_s.sum())),indent=2))
print(summary.to_string());print('peak concurrency',peak)
