"""Original final23 diagnostic paired-day bootstrap; OOS-expanded 2026 refits."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import os,sys,ast,json
import numpy as np,pandas as pd
from legacy import BASE,ROOT,WORK,RESULT,read
sys.path.insert(0,str(BASE/'code/final23_diag'))
from fast_bootstrap import weighted_bootstrap
ns=dict(np=np,weighted_bootstrap=weighted_bootstrap)
tree=ast.parse((BASE/'code/final23_diag/evaluate.py').read_text())
exec(compile(ast.Module(body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ['moments','metric','cell']],type_ignores=[]),'frozen_diag_cell','exec'),ns)
MONTHS=[f'2026-{i:02d}' for i in range(1,12)]
def main(months):
 rows=[];checks=[]
 for scale in ['norm','bps']:
  legs={leg:pd.concat([read(WORK/'trees'/f'{m}_{scale}_{leg}.parquet') for m in months],ignore_index=True) for leg in ['cs','cp']}
  assert legs['cs'].event_id.equals(legs['cp'].event_id)
  mask=legs['cs'].driver.ne('balanced').to_numpy()
  for leg,d in legs.items():
   d=d.loc[mask]
   for group in ['MOMENTUM','DEV','DRV','FORM','FUND']:
    rows.append(dict(period='2026',h=5,target=f'Y_{leg}_{scale}',model='TREE',drop=group,subset='combined',**ns['cell'](d.day.to_numpy(),d.actual.to_numpy(),d.FULL.to_numpy(),d[group].to_numpy(),7)))
  sp=legs['cs'].loc[mask];pe=legs['cp'].loc[mask];spot=sp.driver.eq('spot_dominant').to_numpy()
  ref=pd.read_csv(BASE/'results/2026-12-06_oos2026_run/tables/pooled_metrics.csv')
  for role,choose in [('leading',spot),('following',~spot)]:
   y=np.where(choose,sp.actual,pe.actual);p=np.where(choose,sp.FULL,pe.FULL)
   val=float(np.corrcoef(y,p)[0,1])
   if len(months)==11:
    old=ref[(ref.protocol=='A')&(ref.month=='ALL')&(ref.horizon==5)&(ref.driver=='combined')&(ref.role==role)&(ref.scale==scale)&(ref.model=='T23')].iloc[0]
    err=abs(val-old.ic);checks.append(dict(scale=scale,role=role,ic_new=val,ic_old=old.ic,max_abs_error=err,passed=err<=1e-9))
 label='' if len(months)==11 else '_pilot'
 if len(months)!=11:
  for m in months:
   for scale in ['norm','bps']:
    for leg in ['cs','cp']:
     record=json.loads((WORK/'trees'/f'{m}_{scale}_{leg}.json').read_text());err=record['baseline_max_error']
     checks.append(dict(month=m,scale=scale,leg=leg,max_abs_error=err,passed=err<=1e-9))
 df=pd.DataFrame(rows);df['family_comparisons']=20;df['metrics_per_cell']=2;df['metric_comparisons']=40
 cols=list(pd.read_csv(BASE/'results/2026-12-05_final23_diag/tables/tree_group_retrain.csv',nrows=0).columns)
 df.reindex(columns=cols).to_csv(RESULT/'tables'/f'C_group_retrain_2026{label}.csv',index=False)
 pd.DataFrame(checks).to_csv(RESULT/'tables'/f'check_C_baseline{label}.csv',index=False)
 assert all(c['passed'] for c in checks),checks
if __name__=='__main__':
 assert os.environ.get('SLURM_JOB_ID')
 main(sys.argv[1:] or MONTHS)
