"""Complete the pseudo2025 gate, including reference-only full-year catchup."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import json
import os
from pathlib import Path

import descriptive as d


def main():
    assert os.environ.get('SLURM_JOB_ID')
    d.validate('pseudo2025',d.months_between('2025-01','2025-12'))
    d.primitives();np,pd=d.np,d.pd
    out=d.RESULT/'tables/pseudo2025';ref=d.RESULT/'reference_v2'
    approval=json.loads((d.RESULT/'APPROVED_DEVIATION.json').read_text())
    assert approval['ratio_endpoint_tolerance']==1e-6 and approval['other_tolerance']==1e-9
    rows=[];paths=[]
    for tm in d.months_between('2025-01','2025-12'):
        p=d.BASE/'results/2026-12-03_convergence_monthly/parts/months'/f'{tm}_daily.parquet'
        paths.append(str(p));z=pd.read_parquet(p)
        rows.append(z[(z.D_bin=='all')&z.horizon.isin([1,5])&z.driver.isin(d.GROUPS[1:])])
    data=pd.concat(rows,ignore_index=True)
    calculated=[]
    for (h,g),z in data.groupby(['horizon','driver']):
        calculated.append(d.cv['summarize'](z.sort_values('day'),int(h),7,dict(period='P2c',horizon=h,driver=g,D_bin='all')))
    new=pd.DataFrame(calculated);old=pd.read_csv(ref/'catch_P2c.csv');old=old[old.driver.isin(d.GROUPS[1:])]
    checks=d.compare(new,old,['period','horizon','driver','D_bin'],d.cv['COLS']+[c+s for c in d.cv['METRICS'] for s in ['','_lo','_hi']],'P2c_catchup')
    d.put(new,out/'P2c_catch_recomputed.csv');d.put(pd.DataFrame(checks),out/'P2c_catch_acceptance.csv')
    allchecks=pd.concat([pd.read_csv(out/'acceptance.csv'),pd.read_csv(ref/'acceptance.csv'),pd.DataFrame(checks)],ignore_index=True)
    allowed=allchecks.check.eq('monthly_ic_directions')&allchecks.column.isin(['ratio_ci_lo','ratio_ci_hi'])
    allchecks['effective_tolerance']=np.where(allowed,1e-6,1e-9)
    allchecks['effective_passed']=allchecks.passed | (allowed & (allchecks.max_abs_diff<=1e-6))
    allchecks['approved_deviation']=~allchecks.passed&allchecks.effective_passed
    d.put(allchecks,out/'all_acceptance.csv')
    assert allchecks.effective_passed.all()
    receipt=dict(passed=True,status='Passed with one documented deviation',tolerance=1e-9,ratio_endpoint_tolerance=1e-6,approved_deviation_checks=int(allchecks.approved_deviation.sum()),n_checks=len(allchecks),numeric_cells=int(allchecks.cells.sum()),max_abs_diff=float(allchecks.max_abs_diff.max()),months=d.months_between('2025-01','2025-11'),december_reference_only=True,no_published_A_monthly_table=True,reference_only_paths=paths,job=os.environ['SLURM_JOB_ID'])
    d.put(receipt,d.RESULT/'DRILL_ACCEPTED.json')
    d.put(receipt,d.WORK/'pseudo2025/ACCEPTED.json')
    with (d.RESULT/'ACCEPTANCE.md').open('a') as f:
        f.write(f'\nRehearsal completed: {len(allchecks)} checks and {receipt["numeric_cells"]} numeric cells. Passed with one documented deviation: two ratio-interval endpoints use the approved 1e-6 tolerance; other cells use 1e-9. Maximum absolute difference: {receipt["max_abs_diff"]:.17g}. December 2025 is an annual reference only; monthly A references are reconstructed from stored legacy forecasts.\n' )
    print(json.dumps(receipt,ensure_ascii=False))


if __name__=='__main__':main()
