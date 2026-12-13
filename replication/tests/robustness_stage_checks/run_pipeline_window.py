"""Run a robustness stage fit window from generated upstream inputs, with no reference fallback.

The input root must contain data stage event/lag outputs plus generated model stage model and trading-stage
trading prerequisites where required. The preflight reports missing files before
any numerical imports. This diagnostic window emits no production receipt.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

PACKAGE=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('preflight',PACKAGE/'code/05_sensitivity/preflight.py')
preflight=importlib.util.module_from_spec(spec);spec.loader.exec_module(preflight)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--stage',choices=['Q1','MD'],required=True)
    parser.add_argument('--month',default='2021-01')
    parser.add_argument('--input-data',type=Path,required=True)
    parser.add_argument('--run-root',type=Path,required=True)
    parser.add_argument('--preflight-only',action='store_true')
    args=parser.parse_args()
    source=args.input_data.resolve();root=args.run_root.resolve()
    result=preflight.inspect(args.stage,args.month,source)
    if args.preflight_only:
        print(json.dumps(result,indent=2));raise SystemExit(0 if result['ready'] else 1)
    if not result['ready']:raise FileNotFoundError(json.dumps(result,indent=2))
    if not os.environ.get('SLURM_JOB_ID'):raise RuntimeError('Numerical execution requires Slurm')
    if root==source or source in root.parents:raise ValueError('Output root must be separate from the upstream input root')
    root.mkdir(parents=True,exist_ok=False)
    env=os.environ.copy();manifest=[]
    for key,value in [('DATA','data'),('RESULTS','results'),('WORK','work')]:
        path=root/value;path.mkdir();env['FIN516_'+key+'_DIR']=str(path)
    for rel in result['present']:
        src=source/rel;dest=root/'data'/rel
        dest.parent.mkdir(parents=True,exist_ok=True)
        dest.symlink_to(src.resolve())
        with src.open('rb') as stream:
            digest=hashlib.file_digest(stream,'sha256').hexdigest()
        manifest.append(dict(relative=rel,sha256=digest,bytes=src.stat().st_size))
    # Initialize before importing numerical sources in the isolated subprocess.
    for directory in ['derived/wf_v33_referee_pkg1','derived/signal_dataset_v1/wf_v22_final23_diag']:
        for child in ['tasks','predictions','checks','parts','timing','fit_events']:
            (root/'data'/directory/child).mkdir(parents=True,exist_ok=True)
    (root/'results/2026-12-06_referee_pkg1/tables').mkdir(parents=True,exist_ok=True)
    (root/'results/2026-12-05_final23_diag/tables').mkdir(parents=True,exist_ok=True)
    index=(int(args.month[:4])-2021)*12+int(args.month[5:])-1
    if args.stage=='Q1':
        commands=[['code/05_sensitivity/referee_pkg1/fit.py','month',args.month]]
        threads=2
    else:
        commands=[['code/03_features_models/final23_diag/window.py',str(index)],
                  ['code/03_features_models/final23_diag/predict.py',str(index)]]
        threads=1
    if int(os.environ.get('SLURM_CPUS_PER_TASK','1'))<threads:
        raise RuntimeError('Historical thread configuration requires '+str(threads)+' allocated CPUs')
    env.update({key:str(threads) for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']})
    env['NUMEXPR_NUM_THREADS']='1'
    (root/'provenance.json').write_text(json.dumps(dict(stage=args.stage,month=args.month,
                upstream_inputs=manifest,threads=threads,scope='diagnostic window; no production receipt'),indent=2))
    for argv in commands:
        with (root/(Path(argv[0]).stem+'.log')).open('w') as log:
            subprocess.run(['/usr/bin/time','-v','-o',str(root/(Path(argv[0]).stem+'.time')),
                            sys.executable,str(PACKAGE/argv[0])]+argv[1:],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)


if __name__=='__main__':main()
