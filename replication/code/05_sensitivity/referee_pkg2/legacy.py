"""Parameter-only adapters of frozen legacy fits, preserving float32 serialization."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import analytic as _parity
import ast,os,sys,json,time
from pathlib import Path
import numpy as np,pandas as pd
from prediction_parity import compare_prediction
BASE=Path(_fin_config.resolve('repo', ''))
ROOT=Path(_fin_config.resolve('data', 'derived/signal_dataset_v1'))
WORK=ROOT.parent/'wf_v34_referee_pkg2'
RESULT=BASE/'results/2026-12-06_referee_pkg2'
def previous(m):
 p=pd.Period(m,'M');return [str(p-i) for i in range(12,0,-1)]
def eventpath(m):return ROOT/('dev' if m<'2025' else 'lockbox_'+m[:4])/f'{m}.parquet'
READ=pd.read_parquet
def read(path,*a,**kw):
 p=Path(path)
 if os.environ.get('REF2_REPAIR_E')=='1' and p==ROOT/'lags_v4/K5/2025-12.parquet':p=WORK/'repaired_lags/K5/2025-12.parquet'
 if p.parent==ROOT/'lags_v4/K5' and p.name.startswith('2026-'):p=ROOT/'wf_v30_oos2026/lags/K5'/p.name
 assert WORK not in p.parents or p.exists()
 return READ(p,*a,**kw)
pd.read_parquet=read
def fit(m,mode,group='all',horizons=None,layers=None,audit_hook=None):
 dest=WORK/mode/group/m;dest.mkdir(parents=True,exist_ok=True)
 if (dest/'DONE.json').exists():return
 import importlib.util
 source='horizon' if mode=='horizon_repaired' else mode
 path=Path(__file__).with_name('fit_'+source+'.py')
 spec=importlib.util.spec_from_file_location('ref2_fit_'+source,path)
 fitter=importlib.util.module_from_spec(spec)
 spec.loader.exec_module(fitter)
 ns=vars(fitter)
 ns['OUT']=dest
 months=previous(m)+[m]
 def load(cols,months):return pd.concat([read(eventpath(mo),columns=cols) for mo in months],ignore_index=True)
 ns.update(DEV_MONTHS=months,load_dev=load,HOR=([60] if mode=='horizon_repaired' else [1,5,10,30,60] if mode=='horizon' else [1,5]),ONLY=({'B1s_own','B1s'} if mode=='lead' else {'FULL1s'}),DRIVER='' if group=='all' else group)
 if horizons is not None:ns['HOR']=list(horizons)
 if layers is not None:ns['ONLY']=None if layers=='all' else set(layers)
 ns['AUDIT_HOOK']=audit_hook
 ns['ADAPTER_MONTH']=m
 ns['main']()
 (dest/'DONE.json').write_text(json.dumps({'month':m,'mode':mode,'group':group,'train':previous(m),'source':source,'job':os.environ['SLURM_JOB_ID']}))
def check(m,mode,group):
 checks=[]
 folder={'lead':('wf_v4_K5' if group=='all' else 'wf_v8_'+('perp' if group=='perp_dominant' else 'spot')+'_dom'),'panel':'wf_v9_K5S_roll','horizon':'wf_v4_K5'}[mode]
 for h in ([1,5,10,30,60] if mode=='horizon' else [1,5]):
  a=read(WORK/mode/group/m/'tasks'/f'{m}_h{h}_main_preds.parquet').set_index('event_id')
  b=read(ROOT/folder/'tasks'/f'{m}_h{h}_main_preds.parquet').set_index('event_id')
  assert a.index.equals(b.index),(m,mode,group,h,'IDs')
  cols=[c for c in a if c.startswith('Y_')]
  for c in cols:
   values=a[c].to_numpy();reference=b[c].to_numpy()
   comparison=compare_prediction(values,reference)
   if c.endswith('_actual'):
    comparison.update(policy='actual_outcomes_analytic_band',passed=bool(_parity.matches(reference,values)),ulp_only_pass=False)
    comparison['status']=('exact' if np.array_equal(values,reference) else 'analytic_band') if comparison['passed'] else 'FAIL'
   checks.append(dict(month=m,mode=mode,group=group,h=h,column=c,**comparison))
 report=RESULT/'tables'/f'pilot_{mode}_{group}_{m}_float32_ulp_floor_v3'
 pd.DataFrame(checks).to_csv(report.with_suffix('.csv'),index=False)
 report.with_suffix('.json').write_text(json.dumps(dict(policy='float32_locked_fit_predictions_reference_ulp_or_analytic_floor',
    columns=len(checks),exact_columns=sum(c['exact'] for c in checks),
    ulp_only_columns=sum(c['ulp_only_pass'] for c in checks),
    ulp_only_values=sum(c['ulp_only_values'] for c in checks),
    absolute_floor_columns=sum(c['absolute_floor_pass'] for c in checks),
    absolute_floor_values=sum(c['absolute_floor_values'] for c in checks),
    floor_only_values=sum(c['floor_only_values'] for c in checks),
    over_one_ulp_values=sum(c['over_one_ulp_values'] or 0 for c in checks),
    failed_columns=sum(not c['passed'] for c in checks)),indent=2))
 assert all(c['passed'] for c in checks),checks
if __name__=='__main__':
 assert os.environ.get('SLURM_JOB_ID')
 mode=sys.argv[1];m=sys.argv[2];group=sys.argv[3] if len(sys.argv)>3 else 'all'
 fit(m,mode,group)
 if m.startswith('2025'):check(m,mode,group)
