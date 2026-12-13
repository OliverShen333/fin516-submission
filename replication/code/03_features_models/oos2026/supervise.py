"""Bounded Slurm submission with five-minute blocking waits; no data reads.

The driver is operational orchestration, not a statistical compute job.
Every submitted command and job ID is appended to the authorized result folder.
"""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import subprocess,time,json,datetime,argparse
from pathlib import Path
from safety import BASE,RESULT,SCRATCH

def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def record(note):
    with (RESULT/'WAIT_LOG.md').open('a') as f:f.write(f'\n- {now()} {note}\n')
    print(now(),note,flush=True)

def state(job):
    r=subprocess.run(['sacct','-X','-n','-P','-j',str(job),'--format=JobIDRaw,State'],capture_output=True,text=True,check=True)
    for line in r.stdout.splitlines():
        parts=line.split('|')
        if parts[0]==str(job):return parts[1].split()[0]
    return 'PENDING_ACCOUNTING'

def submit(argv):
    r=subprocess.run(['sbatch',str(BASE/'code/oos2026/run.sbatch')]+argv,capture_output=True,text=True,check=True)
    job=int(r.stdout.strip().split()[-1]);record(f'Submitted {job}: '+ ' '.join(argv))
    with (RESULT/'jobs.jsonl').open('a') as f:f.write(json.dumps(dict(job=job,argv=argv,time=now()))+'\n')
    return job

def wait(jobs):
    started=time.monotonic();hour=0
    while jobs:
        remaining=[]
        for job in jobs:
            s=state(job)
            if s=='COMPLETED':record(f'Job {job} COMPLETED')
            elif s in ['FAILED','CANCELLED','TIMEOUT','OUT_OF_MEMORY','NODE_FAIL','PREEMPTED']:raise RuntimeError(f'Job {job} {s}; inspect logs; no automatic rerun')
            else:remaining.append(job)
        jobs=remaining
        if not jobs:break
        elapsed=time.monotonic()-started
        if elapsed//3600>hour:
            hour=int(elapsed//3600);record('Hourly reassessment: '+str([(j,state(j)) for j in jobs]))
            r=subprocess.run(['squeue','-u',os.environ.get('USER', ''),'-o','%.18i %.10T %.15j %.30R'],capture_output=True,text=True)
            with (RESULT/'WAIT_LOG.md').open('a') as f:f.write('\n```text\n'+r.stdout+'```\n')
        record('Blocking wait 300 seconds: '+str(jobs));time.sleep(300)

def bounded(commands,limit=6):
    running=[]
    last_review=time.monotonic()
    while commands or running:
        pending=[]
        for job in running:
            s=state(job)
            if s=='COMPLETED':record(f'Job {job} COMPLETED')
            elif s in ['FAILED','CANCELLED','TIMEOUT','OUT_OF_MEMORY','NODE_FAIL','PREEMPTED']:raise RuntimeError(f'Job {job} {s}')
            else:pending.append(job)
        running=pending
        while commands and len(running)<limit:running.append(submit(commands.pop(0)))
        if time.monotonic()-last_review>=3600:
            last_review=time.monotonic();record('Hourly bounded-queue reassessment: '+str([(j,state(j)) for j in running]))
            r=subprocess.run(['squeue','-u',os.environ.get('USER', ''),'-o','%.18i %.10T %.15j %.30R'],capture_output=True,text=True)
            with (RESULT/'WAIT_LOG.md').open('a') as f:f.write('\n```text\n'+r.stdout+'```\n')
        if running:record('Bounded queue wait 300 seconds: '+str(running));time.sleep(300)

def main():
    p=argparse.ArgumentParser();p.add_argument('--pilots',default='3509734,3509735');args=p.parse_args()
    wait([int(x) for x in args.pilots.split(',')]);wait([submit(['pilot.py'])])
    assert json.loads((RESULT/'pilot_passed.json').read_text())['passed']
    record('Single-month pilot passed; full eleven-month drill released')
    cmds=[['fit.py','--months',f'2025-{m:02d}','--kind',kind] for m in range(2,12) for kind in ['signal','delay']]
    cmds += [['fit.py','--protocol','B']]
    bounded(cmds)
    # Six compute jobs maximum, then final collection/report after all pass.
    bounded([['acceptance.py'],['evaluate.py'],['diagnostics.py'],['composition.py'],['trading.py']],5)
    wait([submit(['consistency.py']),submit(['validate_trade.py'])])
    wait([submit(['finalize.py'])]);wait([submit(['report.py'])])
    record('ALL DRILL JOBS COMPLETED')
    subprocess.run(['checkquota'],check=True)

if __name__=='__main__':main()
