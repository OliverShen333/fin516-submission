"""Lightweight login-node controller: only queue snapshots and blocking sbatch --wait."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import subprocess,json,time
from pathlib import Path
ROOT=Path(_fin_config.resolve('repo', ''));OUT=Path(_fin_config.resolve('data', 'derived/signal_dataset_v1/wf_v24_delay23'));LOG=OUT/'checks/submissions.jsonl'
def submit(name,script,extra=(),array=None):
 q=subprocess.check_output(['squeue','-u','xs3425','-r','-h','-o','%i|%j'],text=True).splitlines()
 own=sum('|d23-' in x for x in q);size=len(array) if array else 1
 assert own+size<=40,(own,size);assert len(q)+size<=100,(len(q),size)
 args=['sbatch','--wait','--parsable','--job-name='+name]
 if array:args+=['--array='+','.join(map(str,array))+'%19']
 args+=list(extra)+[str(ROOT/'code/delay23/run.sbatch')]+script
 t=time.time();p=subprocess.Popen(args,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True);first=p.stdout.readline().strip();print('SUBMIT',name,first,flush=True)
 with LOG.open('a') as f:f.write(json.dumps(dict(job=first,name=name,args=args,start=t,queue_snapshot=q,own_before=own,size=size))+'\n')
 for line in p.stdout:print(line.rstrip(),flush=True)
 rc=p.wait()
 with LOG.open('a') as f:f.write(json.dumps(dict(job=first,name=name,end=time.time(),elapsed=time.time()-t,returncode=rc))+'\n')
 assert rc==0,(name,first,rc)
 return first
def main():
 if not (OUT/'monthly/2021-01.parquet').exists():submit('d23-pilot-check',['pilot_check.py'],['--cpus-per-task=1','--mem=4G','--dependency=afterok:3505086'])
 def chunks(name,script,indices,extra):
  n=0
  while indices:
   q=subprocess.check_output(['squeue','-u','xs3425','-r','-h','-o','%i|%j'],text=True).splitlines();own=sum('|d23-' in x for x in q)
   size=min(39,40-own,99-len(q),len(indices));assert size>0,(own,len(q))
   group,indices=indices[:size],indices[size:];n+=1;submit(name+str(n),script,extra,group)
 months=[f'{y}-{m:02d}' for y in range(2020,2026) for m in range(1,13)]
 chunks('d23-build-', ['build.py'],[k for k in range(13,72) if not (OUT/'cache'/f'{months[k]}.parquet').exists()],['--cpus-per-task=1','--mem=4G'])
 chunks('d23-fit-', ['fit.py'],[k for k in range(1,60) if not (OUT/'timing'/f'{months[k+12]}.json').exists()],[])
 submit('d23-aggregate',['aggregate.py'],['--cpus-per-task=1','--mem=5G'],list(range(12)))
 submit('d23-merge',['merge.py'],['--cpus-per-task=1','--mem=8G'])
 submit('d23-figures',['figures.py'],['--cpus-per-task=1','--mem=4G'],list(range(8)))
 submit('d23-page',['page.py'],['--cpus-per-task=1','--mem=4G'])
 submit('d23-visual',['visual.py'],['--cpus-per-task=1','--mem=4G'])
 print('PIPELINE COMPLETE',flush=True)
if __name__=='__main__':main()
