"""Run all package unit suites in separate interpreters under the locked Slurm env."""
import json
import os
from pathlib import Path
import subprocess
import sys

P = Path(__file__).resolve().parents[1]
if not os.environ.get('SLURM_JOB_ID'):
    raise RuntimeError('Validation requires Slurm')
out = Path(os.environ['FIN516_WORK_DIR'])/'validation'/('job-'+os.environ['SLURM_JOB_ID'])
out.mkdir(parents=True, exist_ok=True)
fixture=out/'fixture'
env=os.environ.copy()
for name,directory in [('WORK','work'),('DATA','data'),('RESULTS','results'),('PAPER','paper')]:
    env['FIN516_'+name+'_DIR']=str(fixture/directory)
env['FIN516_RUN_ROOT']=str(fixture)
subprocess.run([sys.executable,'-c','import sys; sys.path.insert(0,'+repr(str(P))+'); import config; config.prepare_layout()'],env=env,check=True)
commands = [('package', [str(P/'check_package.py')]), ('static', [str(P/'pipeline/static_gate.py')])]
commands += [(d.name, ['-m','unittest','discover','-s',str(d),'-p','test*.py','-v'])
             for d in sorted((P/'tests').iterdir()) if d.is_dir() and any(d.glob('test*.py'))]
commands += [('models-numeric', [str(P/'tests/model_stage_checks/test_numeric.py')]),
             ('dry-run', [str(P/'pipeline/run.py'),'--dry-run','--run-root',str(out/'full-plan')])]
records = []
for name, args in commands:
    with (out/(name+'.log')).open('w') as log:
        proc = subprocess.run([sys.executable,*args], stdout=log, stderr=subprocess.STDOUT, cwd=P.parent,env=env)
    records.append(dict(check=name, returncode=proc.returncode))
    print(name, proc.returncode, flush=True)
(out/'summary.json').write_text(json.dumps(records,indent=2)+'\n')
raise SystemExit(int(any(r['returncode'] for r in records)))
