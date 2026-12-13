"""One 2026 REF2 window against explicitly retained development references."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd


def main():
    assert os.environ.get('SLURM_JOB_ID')
    parser=argparse.ArgumentParser()
    parser.add_argument('--reference-derived',type=Path,required=True)
    args=parser.parse_args()
    package=Path(__file__).resolve().parents[2]
    directory=package/'code/05_sensitivity/referee_pkg2'
    sys.path.insert(0,str(directory))
    spec=importlib.util.spec_from_file_location('legacy',directory/'legacy.py')
    legacy=importlib.util.module_from_spec(spec);sys.modules['legacy']=legacy;spec.loader.exec_module(legacy)
    rows=[];timing=[]
    for mode,group,hs in [('lead','spot_dominant',[1,5]),('lead','perp_dominant',[1,5]),
                          ('panel','all',[1,5]),('horizon','all',[1,5,10,30,60])]:
        started=time.perf_counter()
        legacy.fit('2026-01',mode,group)
        timing.append(dict(mode=mode,group=group,seconds=time.perf_counter()-started))
        for h in hs:
            relative=Path(mode)/group/'2026-01/tasks'/f'2026-01_h{h}_main_preds.parquet'
            a=pd.read_parquet(legacy.WORK/relative)
            b=pd.read_parquet(args.reference_derived/'wf_v34_referee_pkg2'/relative)
            assert a.event_id.equals(b.event_id),(mode,group,h,'IDs')
            for col in a:
                if not col.startswith('Y_'):continue
                error=float(abs(a[col].to_numpy(float)-b[col].to_numpy(float)).max())
                rows.append(dict(mode=mode,group=group,horizon=h,column=col,
                                 max_abs_error=error,passed=error<=1e-9))
    out=Path(os.environ['FIN516_RESULTS_DIR'])/'2026_refit'
    out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(out/'comparison.csv',index=False)
    (out/'timing.json').write_text(json.dumps(dict(job=os.environ['SLURM_JOB_ID'],timing=timing,
               passed=all(r['passed'] for r in rows)),indent=2))
    print(pd.DataFrame(rows).groupby(['mode','group']).agg({'max_abs_error':'max','passed':'all'}).to_string(),flush=True)
    assert all(r['passed'] for r in rows)


if __name__=='__main__':main()
