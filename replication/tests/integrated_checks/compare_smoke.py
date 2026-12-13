"""Acceptance-only comparisons for completed integrated smoke stages."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import pandas as pd

P=Path(__file__).resolve().parents[2]
parser=argparse.ArgumentParser()
parser.add_argument('--run-root',type=Path,required=True)
parser.add_argument('--reference-data',type=Path,required=True,help='Explicit read-only derived-data root; never a producer input')
parser.add_argument('--reference-results',type=Path,required=True)
parser.add_argument('--output',type=Path,required=True)
parser.add_argument('--packages',default='historical,models,G,H18,GM,T,Q1,MD')
args=parser.parse_args()
if not os.environ.get('SLURM_JOB_ID'):raise RuntimeError('Comparisons require Slurm')
args.output.mkdir(parents=True,exist_ok=True)
data=args.run_root/'data/derived'
signal=data/'signal_dataset_v1'
reference=args.reference_data/'signal_dataset_v1'
records=[]
def command(name,relative,*argv):
    with (args.output/(name+'.log')).open('w') as log:
        proc=subprocess.run([sys.executable,str(P/relative),*map(str,argv)],stdout=log,stderr=subprocess.STDOUT)
    records.append(dict(check=name,returncode=proc.returncode))
for package in args.packages.split(','):
    if package=='historical':
        command('historical','tests/window_pipeline/compare_window.py','--new',signal,'--reference',reference,'--target-end-month','2021-01','--output',args.output/'historical.json')
        command('driver-full','tests/window_pipeline/compare_full_refits.py','--data',signal,'--output',args.output/'driver-full.json')
    elif package=='models':
        command('history','tests/model_stage_checks/compare_history.py','--generated-data',signal,'--generated-results',args.run_root/'results',
                '--reference-data',reference,'--reference-results',args.reference_results,'--include-h13','--out',args.output/'history.json')
        if (signal/'wf_v21_final23/tasks/2021-01_h1_trees.parquet').is_file():
            command('architectures','tests/model_stage_checks/compare_architecture.py',
                    '--final-results',args.run_root/'results','--legacy-results',args.run_root/'results',
                    '--reference-results',args.reference_results,'--out',args.output/'architectures.json')
            command('final-models','tests/model_stage_checks/compare_window.py','--generated',signal/'wf_v21_final23','--reference',reference/'wf_v21_final23','--out',args.output/'final-models.json')
            command('monthly-tables','tests/model_stage_checks/compare_tables.py','--generated-data',signal,'--reference-results',args.reference_results,'--out',args.output/'monthly-tables.json')
    elif package=='G':
        result=[]
        for file in sorted((data/'general_dataset_v2_K5S').glob('*.parquet')):
            a=pd.read_parquet(file);b=pd.read_parquet(args.reference_data/'general_dataset_v2_K5S'/file.name)
            try:pd.testing.assert_frame_equal(a,b,check_exact=True);error=None
            except AssertionError as exc:error=str(exc)
            result.append(dict(month=file.stem,rows=len(a),columns=len(a.columns),passed=error is None,error=error))
        (args.output/'general-features.json').write_text(json.dumps(result,indent=2)+'\n')
        records.append(dict(check='general-features',returncode=int(len(result)!=13 or not all(r['passed'] for r in result))))
    elif package in ['H18','GM']:
        kinds=['wf_v18_unified'] if package=='H18' else ['wf_v23_general23','wf_v25_gmlp23']
        for kind in kinds:
            command(kind,'tests/general_stage_checks/compare_predictions.py','--new',signal/kind/'preds/2021-01.parquet','--reference',reference/kind/'preds/2021-01.parquet',
                    '--output',args.output/(kind+'.json'),*(['--neural'] if kind=='wf_v25_gmlp23' else []))
        if package=='GM':
            command('general-training','tests/general_stage_checks/compare_training.py',
                    '--new',signal/'wf_v25_gmlp23','--reference',reference/'wf_v25_gmlp23',
                    '--new-results',args.run_root/'results/2026-12-05_gmlp23',
                    '--reference-results',args.reference_results/'2026-12-05_gmlp23',
                    '--month','2021-01','--output',args.output/'general-training.json')
    elif package=='T':
        command('delay','tests/trading_stage_checks/compare_smoke.py','--actual',signal/'wf_v24_delay23/monthly/2021-01.parquet',
                '--reference',reference/'wf_v24_delay23/monthly/2021-01.parquet','--out',args.output/'delay.json')
    elif package in ['Q1','MD']:
        if package=='Q1':
            paths=[Path('wf_v33_referee_pkg1/predictions/2021-01.parquet')]
        else:
            paths=[Path('signal_dataset_v1/wf_v22_final23_diag/tasks')/('2021-01'+suffix) for suffix in ['_attrib.csv','_coef.csv']]
        for index,relative in enumerate(paths):
            actual=data/relative;old=args.reference_data/relative
            a=pd.read_parquet(actual) if actual.suffix=='.parquet' else pd.read_csv(actual)
            b=pd.read_parquet(old) if old.suffix=='.parquet' else pd.read_csv(old)
            try:pd.testing.assert_frame_equal(a,b,check_exact=False,atol=1e-9,rtol=1e-8);error=None
            except AssertionError as exc:error=str(exc)
            records.append(dict(check=f'{package}-{index}',returncode=int(error is not None),error=error))
    else:raise ValueError(package)
(args.output/'summary.json').write_text(json.dumps(records,indent=2)+'\n')
print(json.dumps(records,indent=2))
raise SystemExit(int(any(r['returncode'] for r in records)))
