# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
from common import *

def legacy():
 rows=[]
 for k in range(36):
  q=pd.read_csv(OUT/'checks'/f'A_metrics_{k}.csv');assert q.passed.all();rows.append(dict(feature_set='legacy',task='A',part=k,checks=len(q),max_abs_error=q.abs_error.max(),passed=bool(q.passed.all())))
 a=pd.concat([pd.read_csv(OUT/'legacy'/f'A_metrics_{k}.csv') for k in range(36)],ignore_index=True);write_csv(a,RESULT/'tables/legacy_period_metrics.csv',index=False)
 for k in range(61):
  q=pd.read_csv(OUT/'checks'/f'B_path_{k}.csv');assert q.passed.all();rows.append(dict(feature_set='legacy',task='B',part=k,checks=len(q),max_abs_error=q.abs_error.max(),passed=bool(q.passed.all())))
 for k in range(60):
  for h in [5,60]:
   q=pd.read_csv(OUT/'checks'/f'C_metrics_{MONTHS[k]}_{h}.csv');assert q.passed.all();rows.append(dict(feature_set='legacy',task='C',part=f'{k}_{h}',checks=len(q),max_abs_error=q.abs_error.max(),passed=bool(q.passed.all())))
 q=pd.read_csv(RESULT/'tables/D_age_tolerance_supplement_raw.csv');assert q.approved_pass.all();rows.append(dict(feature_set='legacy',task='D',part='age_approved',checks=len(q),max_abs_error=q.abs_error.max(),passed=bool(q.approved_pass.all())))
 write_csv(pd.DataFrame(rows),RESULT/'tables/legacy_gate.csv',index=False)
 for task in 'ABCD':
  qs=[r for r in rows if r['task']==task];print('LEGACY_GATE',task,sum(r['checks'] for r in qs),max(r['max_abs_error'] for r in qs),flush=True)

def cmerge():
 mod=module('rrcagg','code/collinearity_v6/aggregate_v6.py');mod.OUT=OUT/'legacy/C';mod.RESULT=OUT/'legacy/C_tables';mod.TABLE=mod.RESULT;mod.merge()
 specs={'corr_pairs':['h','scale','feature1','feature2'],'vif_by_feature':['h','scale','feature'],'condition_numbers':['h','scale','month'],'constant_columns':['h','scale','month','feature'],'exact_duplicates':['h','scale','month','removed','retained'],'group_importance':['h','target','scale','group']}
 for name,keys in specs.items():
  a=pd.read_csv(mod.TABLE/(name+'.csv'));o=pd.read_csv(HOME/'results/2026-12-02_collinearity/tables'/(name+'.csv'));cols=[c for c in a if c not in keys and pd.api.types.is_numeric_dtype(a[c])]
  assert compare_frames(a,o,keys,cols,'C_table_'+name)
  write_table(a,'legacy_C_'+name+'.csv','legacy')
 for h in [5,60]:
  for suffix in ['', '_bps']:
   name=f'corr_matrix_median_h{h}{suffix}.csv';a=pd.read_csv(mod.TABLE/name);o=pd.read_csv(HOME/'results/2026-12-02_collinearity/tables'/name);cols=[c for c in a if c not in ['scale','feature']];assert compare_frames(a,o,['scale','feature'],cols,'C_table_'+Path(name).stem);write_table(a,'legacy_C_'+name,'legacy')

if __name__=='__main__':
 {'legacy':legacy,'C':cmerge}[sys.argv[1]]()
