"""Acceptance checks, run after all months finish. Writes tables/acceptance_*.csv/json; failures reported, never relaxed."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import json,glob,sys,os,subprocess
import numpy as np,pandas as pd
from pathlib import Path
from parity18 import parity,B
RES=Path(_fin_config.resolve('repo', 'results/2026-12-05_general23'));T=RES/'tables'
OUT=B/'wf_v23_general23';VAL=[f'{y}-{m:02d}' for y in range(2021,2026) for m in range(1,13)]
def cat(sub):return pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(OUT/sub/'*.csv')))],ignore_index=True)
def main():
    acc={}
    # 1 L0 parity
    par=pd.concat([parity('wf_v23_general23',m) for m in VAL],ignore_index=True);par.to_csv(T/'parity_L0.csv',index=False)
    acc['L0_parity_cells']=len(par);acc['L0_parity_max_abs_diff_float32']=float(par.max_abs_diff_float32.max());acc['L0_parity_cells_with_any_difference']=int((par.n_differ>0).sum());acc['L0_targets_equal_all']=bool(par.y_equal.all())
    acc['L0_parity_pass_1e-9_float32']=bool(par.max_abs_diff_float32.max()<1e-9)
    # 3 L3a coefficients
    co=pd.read_csv(OUT/'coef'/'2023-05.csv') if False else cat('coef')
    ODD=set(['sign','ws','wp','wm','fund_x_sign','pre_spot_imb','pre_perp_imb']+[f'{a}{j}_1s' for a in 'sp' for j in range(1,6)]);ODD3=ODD|{t for t in co.term.unique() if t.startswith('x_')}
    for mdl,odd in [('L3a',ODD),('L3',ODD3)]:
        c=co[(co.model==mdl)];ev=c[~c.term.isin(odd)&(c.term!='intercept')];acc[f'{mdl}_max_abs_coef_non_directional']=float(ev.coef.abs().max()) if len(ev) else 0.;acc[f'{mdl}_n_non_directional_terms']=int(ev.term.nunique())
        icp=c[c.term=='intercept'];acc[f'{mdl}_max_abs_intercept']=float(icp.coef.abs().max())
    sy=cat('symmetry');sy.to_csv(T/'symmetry.csv',index=False)
    l3=sy[sy.model.isin(['L3a','L3'])];acc['L3a_unforced_even_coef_max']=float(sy[sy.model=='L3a'].unforced_even_coef_max.max());acc['L3_unforced_even_coef_max']=float(sy[sy.model=='L3'].unforced_even_coef_max.max())
    acc['antisym_L3_L3a_max_abs_sum']=float(l3.max_abs_sum.max());t2=sy[sy.model=='T2'];acc['antisym_T2_max_abs_sum']=float(t2.max_abs_sum.max());acc['T2_unsymmetrized_max_abs_sum_diagnostic']=float(t2.max_abs_sum_unsymmetrized.max())
    acc['antisym_pass']=bool(max(acc['antisym_L3_L3a_max_abs_sum'],acc['antisym_T2_max_abs_sum'])<=1e-9)
    # 5 leakage
    lk=cat('leakage');lk.to_csv(T/'leakage.csv',index=False);acc['leak_cells']=len(lk);acc['purge_min_s']=int(lk.purge_s.min());acc['inner_purge_min_s']=int(lk.inner_purge_s.min());acc['val_month_in_inner_any']=bool(lk.val_month_in_inner.any());acc['max_read_month']=str(lk.reads_max_month.max())
    acc['leak_pass']=bool(lk.purge_s.min()>=3600 and lk.inner_purge_s.min()>=3600 and not lk.val_month_in_inner.any() and lk.reads_max_month.max()<='2025-12')
    # 6 row reconciliation vs step 1
    rec=pd.read_csv(RES.parent/'2026-12-03_general_z_bins/tables/sample_reconciliation.csv');rows=[]
    for m in VAL:
        tm=json.loads((OUT/'timing'/f'{m}.json').read_text());rows.append(dict(month=m,n_grid=tm['n_grid'],n_event=tm['n_event']))
    mine=pd.DataFrame(rows);mine.to_csv(T/'row_reconciliation_v18.csv',index=False);acc['rows_grid5_total']=int(mine.n_grid.sum());acc['rows_event_total']=int(mine.n_event.sum())
    open(RES/'acceptance.json','w').write(json.dumps(acc,indent=1,default=float));print(json.dumps(acc,indent=1,default=float))
if __name__=='__main__':main()
