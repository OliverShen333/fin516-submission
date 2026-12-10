"""Parameterized Slurm pipeline; formal sample always requires the real token.

This operational driver performs no statistical computations on the login node.
The drill's pilot gate is managed by supervise.py; use this driver after a
successful drill to run another explicitly supplied test-month list.
"""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
from safety import parser,authorize,RESULT,SCRATCH,previous,validate
from supervise import bounded,wait,submit,record
import subprocess

def main():
    p=parser(__doc__);p.add_argument('--prepare',action='store_true');args=authorize(p.parse_args())
    common=['--sample',args.sample,'--months',','.join(args.months),'--output',str(args.output),'--result',str(args.result)]
    if args.prepare:
        months=sorted(set(args.months+[m for tm in args.months for m in previous(tm)]))
        validate(args.sample,months)
        prep=['--sample',args.sample,'--months',','.join(months),'--output',str(args.output),'--result',str(args.result)]
        wait([submit(['prepare.py']+prep)])
    commands=[['fit.py']+common+['--index',str(i),'--kind',kind] for i in range(len(args.months)) for kind in ['signal','delay']]
    commands.append(['fit.py']+common+['--protocol','B'])
    bounded(commands,6)
    checks=[['evaluate.py']+common,['diagnostics.py']+common,['composition.py']+common,['trading.py']+common]
    if args.sample=='pseudo2025':checks.append(['acceptance.py']+common)
    bounded(checks,5)
    wait([submit(['consistency.py']+common)])
    wait([submit(['finalize.py']+common)])
    wait([submit(['report.py']+common)])
    subprocess.run(['checkquota'],check=True)

if __name__=='__main__':main()
