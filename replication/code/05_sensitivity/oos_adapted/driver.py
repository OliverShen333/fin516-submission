"""Operational submission only; all computations are Slurm jobs, waits use approved script."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import subprocess,json,datetime,time
from pathlib import Path
B=Path(_fin_config.resolve('repo', ''));R=B/'results/2026-12-06_oos2026_run';C=R/'code';O=Path(_fin_config.resolve('data', 'derived/signal_dataset_v1/wf_v30_oos2026'))
COMMON=['--sample','oos2026','--months',','.join(f'2026-{m:02}' for m in range(1,12)),'--output',str(O),'--result',str(R)]
def submit(command):
    full=['sbatch',str(C/'run.sbatch')]+list(map(str,command))
    out=subprocess.check_output(full,text=True);job=out.strip().split()[-1]
    with (R/'jobs.jsonl').open('a') as f:f.write(json.dumps(dict(job=job,command=full,time=datetime.datetime.now(datetime.timezone.utc).isoformat()))+'\n')
    print(out.strip(),command,flush=True);return job
def wait(jobs):
    began=time.monotonic();hour=0
    while True:
        subprocess.run(['bash',str(B/'.agents/scripts/wait_slurm.sh'),'300',str(R/'WAIT_LOG.md')]+jobs,check=True)
        q=subprocess.check_output(['squeue','-h','-r','-j',','.join(jobs)],text=True)
        if not q.strip():break
        if int((time.monotonic()-began)//3600)>hour:
            hour+=1
            with (R/'WAIT_LOG.md').open('a') as f:f.write('\nHourly reassessment: jobs remain active; original resource request retained.\n'+q+'\n')
    status=subprocess.check_output(['sacct','-n','-X','-P','-j',','.join(jobs),'--format=JobIDRaw,State,ExitCode'],text=True)
    print(status,flush=True)
    states={line.split('|')[0]:line.split('|')[1] for line in status.splitlines() if '|' in line}
    if any(states.get(j)!='COMPLETED' for j in jobs):raise RuntimeError('Stopped after failed job; no automatic rerun: '+status)
def batch(commands,limit=8):
    for k in range(0,len(commands),limit):wait([submit(c) for c in commands[k:k+limit]])
if __name__=='__main__':
    assert (R/'tables/preparation_completed.json').exists()
    assert (R/'tables/lag_2026_independent_checks.csv').exists()
    jobs=[[C/'fit_adapted.py']+COMMON+['--index',str(i),'--kind',kind] for i in range(11) for kind in ['signal','delay']]
    jobs.append([C/'fit_adapted.py']+COMMON+['--protocol','B'])
    batch(jobs)
    batch([[C/'reconcile.py'],['evaluate.py']+COMMON,['diagnostics.py']+COMMON,['composition.py']+COMMON,['trading.py']+COMMON],5)
    batch([['consistency.py']+COMMON])
    (R/'computation_completed.json').write_text(json.dumps(dict(time=datetime.datetime.now(datetime.timezone.utc).isoformat())))
    print('COMPUTATION_COMPLETE',flush=True)
