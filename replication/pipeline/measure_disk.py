"""Sample this run's logical bytes under Slurm without traversing input links."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--run-root',type=Path,required=True)
parser.add_argument('--seconds',type=int,default=7200)
args=parser.parse_args()
if not os.environ.get('SLURM_JOB_ID'):raise RuntimeError('Disk sampling requires Slurm')
out=args.run_root/'work/disk_samples.jsonl'
deadline=time.monotonic()+args.seconds
peak=0;samples=0
with out.open('a') as stream:
    while time.monotonic()<deadline and not (args.run_root/'work/disk.stop').exists():
        size=int(subprocess.check_output(['du','-sb',str(args.run_root)]).split()[0])
        peak=max(peak,size);samples+=1
        stream.write(json.dumps(dict(unix_time=time.time(),logical_bytes=size,peak_logical_bytes=peak))+'\n');stream.flush()
        time.sleep(30)
(args.run_root/'work/disk_peak.json').write_text(json.dumps(dict(samples=samples,peak_logical_bytes=peak,
    follows_input_links=False,sampling_interval_s=30,job_id=os.environ['SLURM_JOB_ID']),indent=2)+'\n')
