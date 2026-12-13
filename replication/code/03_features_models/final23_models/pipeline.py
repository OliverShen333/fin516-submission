"""Ordered model stage stage adapter; execute inside an allocated locked environment.

No nested scheduling and no delivered-result inputs. --list emits command
vectors in execution order. --smoke computes one full-sized 2021-01 window;
it never performs the 60-window reductions or emits a production receipt.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

BASE = Path(__file__).resolve().parents[1]
PACKAGE = BASE.parents[1]
MONTHS = [f'{y}-{m:02d}' for y in range(2021, 2026) for m in range(1, 13)]


def commands(stage, smoke=False):
    """Return (package, script, args, thread profile) in dependency order."""
    count = 1 if smoke else 60
    plan = []

    def add(package, script, *args):
        profile = 'lasso' if package in ('lasso_v16','rerun23_models') else ('legacy' if package == 'models_v13' else 'final')
        plan.append(dict(package=package, script=script+'.py',
                         args=[str(v) for v in args], profile=profile))

    if stage == 'H13':
        add('models_v13', 'selection')
        for k in range(count):
            add('models_v13', 'fit', k)
            if k == 0:
                add('models_v13', 'check_pilot')
            add('models_v13', 'evaluate', 'month', k)
        if not smoke:
            for k in range(36): add('models_v13', 'evaluate', 'period', k)
            add('models_v13', 'merge')
    elif stage == 'H16':
        for k in range(count+1): add('lasso_v16', 'sel_job', k)
        if not smoke:
            add('lasso_v16', 'aggregate')
            for k in range(60): add('lasso_v16', 'core_fit', k)
            for k in range(12): add('lasso_v16', 'core_eval', k)
            add('lasso_v16', 'acc_path')
            add('lasso_v16', 'acc_alpha1se')
    elif stage in ('H17', 'M'):
        package = 'mlp_v17' if stage == 'H17' else 'final23_models'
        for scale in ('norm', 'bps'): add(package, 'select_arch', scale)
        add(package, 'freeze')
        for k in range(count):
            if stage == 'M': add(package, 'fit_trees', k)
            add(package, 'fit_window', k)
            add(package, 'eval_mlp', 'month', k)
        if not smoke:
            for k in range(36): add(package, 'eval_mlp', 'period', k)
            for kind in ('legs', 'dbin'):
                for k in range(12): add(package, 'eval_mlp', kind, k)
            add(package, 'merge_mlp' if stage == 'H17' else 'merge')
        if stage == 'M':
            add(package, 'acceptance', *(['--partial'] if smoke else []))
    elif stage == 'replacement':
        package = 'rerun23_models'
        # These are newly recomputed historical comparisons, not frozen tables.
        add(package, 'reproduce', 'pilot')
        if smoke:
            return plan
        for k in range(60): add(package, 'legacy_window', k)
        for k in range(36): add(package, 'reproduce', 'A', k)
        for h in (5,60): add(package, 'legacy_tables', 'C', h)
        for h in (1,5): add(package, 'legacy_tables', 'D', h)
        add(package, 'd_tolerance')
        add(package, 'finish_legacy')
        add(package, 'final', 'select')
        for k in range(60): add(package, 'final', 'month', k)
        for k in range(48): add(package, 'aggregate', 'A', k)
        add(package, 'aggregate', 'B')
        for protocol, horizons in (('K5S', (1,5)), ('K5_legacy_protocol', (5,60))):
            for h in horizons: add(package, 'aggregate', 'C', protocol, h)
        for h in (1,5): add(package, 'aggregate', 'D', h)
        add(package, 'path_acceptance')
        add(package, 'delivery')
        add(package, 'final_evidence', 'supplements')
        add(package, 'final_evidence', 'summary')
    else:
        raise ValueError(stage)
    return plan


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage', required=True, choices=('H13','H16','H17','M','replacement'))
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--list', action='store_true', help='Emit ordered commands without importing model packages.')
    p.add_argument('--step',type=int,help='Execute one entry of the ordered --list plan; launcher owns dependencies.')
    args = p.parse_args(argv)
    if os.environ.get('FIN516_SMOKE','').lower() in ('1','true','yes'):
        args.smoke=True
    plan = commands(args.stage, args.smoke)
    if args.list:
        steps=[dict(id=str(i),depends=[] if i==0 else [str(i-1)],
                    command=[sys.executable,'-u',str(BASE/s['package']/s['script']),*s['args']],
                    **s) for i,s in enumerate(plan)]
        print(json.dumps({'stage': args.stage, 'smoke': args.smoke, 'steps': steps}, indent=2))
        return
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('Numerical stages require an allocated Slurm job.')
    for name in ('FIN516_DATA_DIR','FIN516_RESULTS_DIR','FIN516_WORK_DIR'):
        if not os.environ.get(name): raise RuntimeError(f'{name} must name this run root.')
    sys.path.insert(0, str(PACKAGE))
    import config
    # Baseline config can expose a dangling results compatibility link.
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    logdir = config.WORK_DIR/'logs'/('models_'+args.stage+('_smoke' if args.smoke else ''))
    logdir.mkdir(parents=True, exist_ok=True)
    for i, step in enumerate(plan):
        if args.step is not None and i!=args.step:continue
        env = os.environ.copy()
        threads = {'legacy':'1','lasso':'2','final':'4'}[step['profile']]
        env.update(OPENBLAS_NUM_THREADS=threads, MKL_NUM_THREADS=threads,
                   OMP_NUM_THREADS=threads, NUMEXPR_NUM_THREADS=('2' if step['profile']=='lasso' else '1'),
                   MLP_THREADS='4', PYTHONNOUSERSITE='1')
        # check_pilot evaluates the full first-window output, not a reduced fit.
        if step['script'] == 'check_pilot.py': env['V13_TAG_PREFIX']=''
        directory = BASE/step['package']
        cmd = [sys.executable, '-u', str(directory/step['script']), *step['args']]
        label = f'{i:04d}_{step["package"]}_{Path(step["script"]).stem}'
        t0 = time.monotonic()
        with (logdir/(label+'.log')).open('x') as output:
            proc = subprocess.run(['/usr/bin/time','-v','-o',str(logdir/(label+'.time')),*cmd],
                                  cwd=directory, env=env, stdout=output, stderr=subprocess.STDOUT)
        record = dict(step=step, command=cmd, elapsed_s=time.monotonic()-t0,
                      returncode=proc.returncode, diagnostic_smoke=args.smoke)
        (logdir/(label+'.json')).write_text(json.dumps(record, indent=2)+'\n')
        print(json.dumps(record), flush=True)
        if proc.returncode:
            raise RuntimeError(f'model stage step failed; inspect {logdir/(label+".log")}')
    if args.step is not None and not 0<=args.step<len(plan):
        raise ValueError('step outside the declared command list')


if __name__ == '__main__':
    main()
