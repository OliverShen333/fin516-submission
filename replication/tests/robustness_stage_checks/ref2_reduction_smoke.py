"""Complete REF2 reductions from explicit historical prediction inputs.

General-grid D and final closeout run with --closeout-only after the E repair.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import shutil
import sys
import time

import numpy as np
import pandas as pd


def main():
    assert os.environ.get('SLURM_JOB_ID')
    parser=argparse.ArgumentParser()
    parser.add_argument('--reference-data',type=Path,required=True)
    parser.add_argument('--reference-results',type=Path,required=True)
    parser.add_argument('--run-root',type=Path,required=True)
    parser.add_argument('--repair-only',action='store_true')
    parser.add_argument('--closeout-only',action='store_true')
    args=parser.parse_args()
    args.repair_only=args.repair_only or args.closeout_only
    started=time.perf_counter();root=args.run_root.resolve()
    root.mkdir(parents=True,exist_ok=args.repair_only)
    for key,value in [('DATA','data'),('RESULTS','results'),('WORK','work')]:
        path=root/value;path.mkdir(exist_ok=args.repair_only);os.environ['FIN516_'+key+'_DIR']=str(path)
    derived=root/'data/derived';derived.mkdir(exist_ok=args.repair_only)
    signal=derived/'signal_dataset_v1';signal.mkdir(exist_ok=args.repair_only)
    reference=args.reference_data/'derived'
    for name in ['dev','lockbox_2025','lockbox_2026','wf_v4_K5','wf_v8_perp_dom','wf_v8_spot_dom','wf_v9_K5S_roll','wf_v31_oos2026_desc','wf_v30_oos2026']:
        if not (signal/name).exists():(signal/name).symlink_to(reference/'signal_dataset_v1'/name,target_is_directory=True)
    work=derived/'wf_v34_referee_pkg2';work.mkdir(exist_ok=args.repair_only)
    for name in ['lead','panel','horizon','trees','horizon_repaired','horizon_final23','horizon_final23_repaired','general_tree','general_mlp']:
        if not (work/name).exists():(work/name).symlink_to(reference/'wf_v34_referee_pkg2'/name,target_is_directory=True)
    result=root/'results'
    for name in ['2026-12-05_rerun23_lead_stability','2026-12-06_oos2026_desc',
                 '2026-12-06_oos2026_run','2026-12-03_regime_events','2026-12-05_final23_diag']:
        if not (result/name).exists():(result/name).symlink_to(args.reference_results/name,target_is_directory=True)
    out=result/'2026-12-06_referee_pkg2/tables';out.mkdir(parents=True,exist_ok=args.repair_only)
    for name in ['E_cache_repair_qc.csv','E_pilot_repair.csv','E_protected_file_hashes.json',
                 'E_rebuilt_event_targets.csv','E_historical_impact.json']:
        shutil.copy2(args.reference_results/'2026-12-06_referee_pkg2/tables'/name,out/name)
    package=Path(__file__).resolve().parents[2]
    directory=package/'code/05_sensitivity/referee_pkg2'
    commands=([['tables.py','A'],['tables.py','B'],['tables.py','E'],['c_tables.py']] if not args.repair_only else [])
    commands += ([['d_tables.py'],['finalize.py']] if args.closeout_only else
                 [['horizon_final23.py','summary'],['e_finish.py']])
    for command in commands:
        subprocess.run([sys.executable,str(directory/command[0])]+command[1:],check=True)
    rows=[]
    names=['A_lead_2026','B_monthly_2026','C_group_retrain_2026','E_horizon_2026','E_horizon_final23_disambiguation']
    if args.closeout_only:names+=['D_general_2026']
    for name in names:
        a=pd.read_csv(out/(name+'.csv'))
        b=pd.read_csv(args.reference_results/f'2026-12-06_referee_pkg2/tables/{name}.csv')
        assert a.shape==b.shape and list(a)==list(b),(name,a.shape,b.shape)
        for col in a.select_dtypes(include='number'):
            passed=bool(np.isclose(a[col],b[col],atol=1e-9,rtol=1e-8,equal_nan=True).all())
            rows.append(dict(table=name,column=col,rows=len(a),passed=passed))
    pd.DataFrame(rows).to_csv(root/'comparison.csv',index=False)
    (root/'summary.json').write_text(json.dumps(dict(job=os.environ['SLURM_JOB_ID'],checks=len(rows),
                 passed=all(r['passed'] for r in rows),seconds=time.perf_counter()-started,
                 provenance='historical forecast reduction only; upstream fitting excluded'),indent=2))
    print('REF2_REDUCTIONS',len(rows),all(r['passed'] for r in rows),flush=True)
    assert all(r['passed'] for r in rows)


if __name__=='__main__':main()
