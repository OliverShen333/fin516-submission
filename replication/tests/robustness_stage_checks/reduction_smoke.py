"""Development-only complete REF1 reducer test using explicit reference parts.

This validates reduction and import closure, not upstream fitting or raw inputs.
All writes are confined to the supplied new run root.
"""
import argparse
import importlib.util
import json
import os
from pathlib import Path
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
    args=parser.parse_args()
    started=time.perf_counter()
    root=args.run_root.resolve()
    if root.exists():raise FileExistsError(root)
    root.mkdir(parents=True)
    for key,value in [('DATA','data'),('RESULTS','results'),('WORK','work')]:
        path=root/value;path.mkdir()
        os.environ['FIN516_'+key+'_DIR']=str(path)
    data=root/'data/derived';data.mkdir()
    source=args.reference_data/'derived'
    signal=data/'signal_dataset_v1';signal.mkdir()
    for name in ['dev','lockbox_2025','lags_v4','wf_v21_final23','wf_v24_delay23']:
        (signal/name).symlink_to(source/'signal_dataset_v1'/name,target_is_directory=True)
    work=data/'wf_v33_referee_pkg1';work.mkdir()
    for name in ['parts','checks']:
        (work/name).mkdir()
        for path in (source/'wf_v33_referee_pkg1'/name).glob('*'):
            if path.is_file() and path.name!='acceptance.json':shutil.copy2(path,work/name/path.name)
    result=root/'results'
    for name in ['2026-12-05_final23_models','2026-12-05_net_returns_grid']:
        (result/name).symlink_to(args.reference_results/name,target_is_directory=True)
    (result/'2026-12-06_referee_pkg1/tables').mkdir(parents=True)
    package=Path(__file__).resolve().parents[2]
    directory=package/'code/05_sensitivity/referee_pkg1'
    sys.path.insert(0,str(directory))
    spec=importlib.util.spec_from_file_location('ref1_finalizer',directory/'finalize.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    module.main()
    rows=[]
    for name in ['A_baselines','B_formation_decomposition','B_edge_cases','C1_bridge','C2_breakeven','C3_capacity']:
        a=pd.read_csv(result/f'2026-12-06_referee_pkg1/tables/{name}.csv')
        b=pd.read_csv(args.reference_results/f'2026-12-06_referee_pkg1/tables/{name}.csv')
        assert a.shape==b.shape and list(a)==list(b),(name,a.shape,b.shape)
        for column in a:
            if pd.api.types.is_numeric_dtype(a[column]):
                passed=bool(np.isclose(a[column],b[column],atol=1e-9,rtol=1e-8,equal_nan=True).all())
            else:passed=a[column].fillna('').equals(b[column].fillna(''))
            rows.append(dict(table=name,column=column,rows=len(a),passed=passed))
        assert all(r['passed'] for r in rows),name
    pd.DataFrame(rows).to_csv(root/'reducer_comparison.csv',index=False)
    (root/'summary.json').write_text(json.dumps(dict(job=os.environ['SLURM_JOB_ID'],
            checks=len(rows),passed=True,seconds=time.perf_counter()-started,
            scope='historical-part reduction only; no raw-only receipt'),indent=2))
    print('REF1_REDUCTION_PASS',len(rows),flush=True)


if __name__=='__main__':main()
