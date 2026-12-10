"""Approved E-only past-boundary repair; assert exact invariants and patch two cells."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import ast,os,json
import numpy as np,pandas as pd
from legacy import BASE,ROOT,WORK,RESULT,READ
assert os.environ.get('SLURM_JOB_ID')
src=(BASE/'code/missing_v4/build_lags_v4.py').read_text();tree=ast.parse(src)
class Adapt(ast.NodeTransformer):
 def visit_Assign(self,n):
  if any(isinstance(t,ast.Name) and t.id=='OUT' for t in n.targets):return ast.copy_location(ast.Assign(targets=n.targets,value=ast.Name(id='REPAIR_OUT',ctx=ast.Load())),n)
  return self.generic_visit(n)
tree=Adapt().visit(tree)
tree.body=[n for n in tree.body if not (isinstance(n,ast.If) and '__name__' in ast.unparse(n.test)) and not (isinstance(n,ast.Expr) and isinstance(n.value,ast.Call) and isinstance(n.value.func,ast.Name) and n.value.func.id=='main')]
ns={'REPAIR_OUT':WORK/'rebuilt_lags_raw'};exec(compile(ast.fix_missing_locations(tree),'frozen_missing_v4_build_lags','exec'),ns)
ns['DEV_MONTHS']=[str(p) for p in pd.period_range('2020-01','2026-11',freq='M')]
ns['main'](ns['DEV_MONTHS'].index('2025-12'))
old=READ(ROOT/'lags_v4/K5/2025-12.parquet');new=READ(WORK/'rebuilt_lags_raw/K5/2025-12.parquet')
assert old.event_id.equals(new.event_id)
checks=[]
for h in [1,5,10,30,60]:
 cols=[f'{a}{j}_h{h}' for a in 'sp' for j in range(1,6)]+[f'age_max_{a}_h{h}' for a in 'sp']+[f'hist_ok_h{h}']
 for col in cols:
  x=old[col].to_numpy(float);y=new[col].to_numpy(float);err=float(np.nanmax(abs(x-y),initial=0));passed=bool(np.array_equal(x,y,equal_nan=True));checks.append(dict(kind='history_and_eligibility',column=col,max_abs_error=err,newly_finite=0,passed=passed));assert passed,(col,err)
 for leg in 'sp':
  col=f'y{leg}_h{h}';x=old[col].to_numpy(float);y=new[col].to_numpy(float);finite=np.isfinite(x);err=float(np.max(abs(x[finite]-y[finite]),initial=0));extended=(~finite)&np.isfinite(y)
  checks.append(dict(kind='target_endpoints',column=col,max_abs_error=err,newly_finite=int(extended.sum()),passed=bool(np.array_equal(x[finite],y[finite]) and np.isfinite(y).all())));assert checks[-1]['passed'],checks[-1]
  expected=(old.event_id.eq('rms2_1767225564').to_numpy() if h==60 else np.zeros(len(old),bool));assert np.array_equal(extended,expected),(col,extended.sum())
# The raw builder also reconstructs endpoint-age diagnostics; the E-only input
# retains all old metadata and changes just the two explicitly authorized cells.
patched=old.copy();event=old.event_id.eq('rms2_1767225564')
for col in ['ys_h60','yp_h60']:patched.loc[event,col]=new.loc[event,col].to_numpy()
for col in old:
 if col not in ['ys_h60','yp_h60']:assert old[col].equals(patched[col]),col
 else:assert np.array_equal(old.loc[~event,col],patched.loc[~event,col],equal_nan=True),col
dest=WORK/'repaired_lags/K5/2025-12.parquet';dest.parent.mkdir(parents=True,exist_ok=True);assert not dest.exists();patched.to_parquet(dest,index=False)
raw=READ(ROOT/'lockbox_2025/2025-12.parquet',columns=['event_id','start','sign','D']).loc[lambda x:x.event_id.eq('rms2_1767225564')].iloc[0]
prices=ns['prices'](ns['DEV_MONTHS'].index('2025-12'));clock=prices.clock.to_numpy();lp=np.log(prices[['spot','perp']].to_numpy())*1e4
values={};sources={}
for j,leg in enumerate('sp'):
 endpoints=[]
 for endpoint in [raw.start,raw.start+60]:
  ix=np.searchsorted(clock,endpoint);assert clock[ix]==endpoint
  while ix>=0 and not np.isfinite(lp[ix,j]):ix-=1
  assert ix>=0 and clock[ix]<=endpoint;endpoints.append(lp[ix,j]);sources[f'{leg}_{int(endpoint-raw.start)}_source_clock']=int(clock[ix])
 value=endpoints[1]-endpoints[0];computed=float(patched.loc[event,f'y{leg}_h60'].iloc[0]);assert abs(value-computed)<=1e-10
 values[f'y{leg}_h60']=computed
values.update(event_id=raw.event_id,start=int(raw.start),target_endpoint=int(raw.start+60),sign=int(raw.sign),D=float(raw.D),Y_cs_bps=raw.sign*values['ys_h60'],Y_cp_bps=-raw.sign*values['yp_h60'],**sources)
values['Y_cs_norm']=values['Y_cs_bps']/raw.D;values['Y_cp_norm']=values['Y_cp_bps']/raw.D
pd.DataFrame([values]).to_csv(RESULT/'tables/E_rebuilt_event_targets.csv',index=False)
# No 2021-2025 rolling training window contains December 2025; both historical
# evaluation universes remove this event through their known sample-end guard.
from legacy import previous
validation=[f'{y}-{m:02d}' for y in range(2021,2026) for m in range(1,13)]
assert all('2025-12' not in previous(m) for m in validation)
legacy=READ(ROOT/'wf_v4_K5/tasks/2025-12_h60_main_preds.parquet',columns=['event_id'])
final23=READ(ROOT/'wf_v26_supp23/monthly/2025-12_h60.parquet',columns=['event_id'])
assert not legacy.event_id.eq(raw.event_id).any() and not final23.event_id.eq(raw.event_id).any()
impact=dict(event_id=raw.event_id,changed_training_windows_2021_2025=0,in_legacy_2025_h60_evaluation=False,in_final23_2025_h60_evaluation=False,change_to_2021_2025_r2=0,change_to_2021_2025_ic=0,reason='No training window contains Dec2025; year-end h60 guard excludes the event from both historical evaluation files',original_files_modified=False)
(RESULT/'tables/E_historical_impact.json').write_text(json.dumps(impact,indent=2))
pd.DataFrame(checks).to_csv(RESULT/'tables/E_cache_repair_qc.csv',index=False)
print(pd.DataFrame(checks).query('newly_finite>0').to_string(index=False))
