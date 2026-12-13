"""Explicit stored-input development regressions, never production receipts."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

P=Path(__file__).resolve().parents[2]
parser=argparse.ArgumentParser()
parser.add_argument('--output',type=Path,required=True)
args=parser.parse_args()
if not os.environ.get('SLURM_JOB_ID'):raise RuntimeError('Regression checks require Slurm')
args.output.mkdir(parents=True,exist_ok=True)
spec=importlib.util.spec_from_file_location('claim_checks',P/'pipeline/claim_checks.py')
claims=importlib.util.module_from_spec(spec);spec.loader.exec_module(claims)
try:claims.check(P/'stored_results',args.output/'literal_reference_checks.json')
except RuntimeError:pass
report=json.loads((args.output/'literal_reference_checks.json').read_text())
bad=[r for r in report['checks'] if not r['passed'] and 'reason' not in r]
missing=[r['id'] for r in report['checks'] if 'reason' in r]
print(json.dumps(dict(stored_claim_failures=bad,unavailable_reference_inputs=missing)),flush=True)
env=dict(os.environ,FIN516_MODE='stored',FIN516_RESULTS_DIR=str(P/'stored_results'),FIN516_WORK_DIR=str(args.output/'runtime'))
subprocess.run([sys.executable,str(P/'rebuild.py'),'--mode','stored','--output',str(args.output/'replay')],env=env,check=True)
subprocess.run([sys.executable,str(P/'compare_paper_build.py'),'--pdf-only',str(P.parent/'paper/build/main.pdf'),
                str(args.output/'replay/paper/build/main.pdf'),str(args.output/'delivered_pdf')],env=env,check=True)
comparison=json.loads((args.output/'delivered_pdf/comparison.json').read_text())
if comparison['text_different_pages']:raise RuntimeError('Printed text changed')
if bad:raise RuntimeError('A typed empirical assertion disagrees with the retained public tables')
