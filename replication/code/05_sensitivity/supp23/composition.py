"""Execute original composition functions in an isolated namespace, redirect outputs."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
from common import *
def namespace():
 ns=dict(np=np,pd=pd,Path=Path,json=json,os=os,sys=sys)
 tree=ast.parse((BASE/'code/regime_v9/common.py').read_text())
 for node in tree.body:
  if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id in ['PERIODS','TARGETS','PAIRS','REPS'] for t in node.targets):
   exec(compile(ast.Module(body=[node],type_ignores=[]),'legacy_common','exec'),ns)
  elif isinstance(node,ast.FunctionDef):exec(compile(ast.Module(body=[node],type_ignores=[]),'legacy_common','exec'),ns)
 for node in ast.parse((BASE/'code/regime_v9/composition.py').read_text()).body:
  if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='DRIVERS' for t in node.targets):exec(compile(ast.Module(body=[node],type_ignores=[]),'legacy_composition','exec'),ns)
  elif isinstance(node,ast.FunctionDef) and node.name in ['basecells','part']:exec(compile(ast.Module(body=[node],type_ignores=[]),'legacy_composition','exec'),ns)
 ns.update(OUT=BASE/'results/2026-12-02_regime_variation',PARTS=BASE/'results/2026-12-02_regime_variation/parts')
 return ns
def run(h):
 init();t0=time.perf_counter();ns=namespace();tg=ns['TARGETS'];saved={}
 cols=['event_id','day','D','driver','act_common']+[t+s for t in tg for s in ['_actual','_L0','_B1s','_FULL1s']]
 old=pd.concat([pd.read_parquet(ROOT/'wf_v9_K5S_roll/tasks'/f'{m}_h{h}_main_preds.parquet',columns=cols) for m in VAL],ignore_index=True)
 def write(rows,name,horizon):saved[name]=pd.DataFrame(rows)
 ns['readpred']=lambda *a,**kw:old;ns['write']=write
 ns['part'](h)
 actual=saved['composition_adjusted'];ref=pd.read_csv(ns['OUT']/'tables/composition_adjusted.csv');ref=ref[ref.horizon==h].reset_index(drop=True)
 assert len(ref)==len(actual),(len(ref),len(actual))
 checks=[]
 for col in ref:
  if pd.api.types.is_numeric_dtype(ref[col]):
   a=pd.to_numeric(actual[col]).to_numpy(float);b=ref[col].to_numpy(float)
   same=np.allclose(a,b,atol=1e-9,rtol=0,equal_nan=True);finite=np.isfinite(a)&np.isfinite(b)
   err=float(np.max(abs(a[finite]-b[finite]),initial=0))
  else:
   same=(actual[col].fillna('').astype(str).to_numpy()==ref[col].fillna('').astype(str).to_numpy()).all();err=0 if same else np.inf
  checks.append(dict(horizon=h,column=col,rows=len(ref),max_abs_diff=err,passed=bool(same)))
 savecsv(checks,TABLES/f'legacy_composition_reconciliation_h{h}.csv')
 savecsv(actual.assign(feature_set='legacy36',reference='pooled_P0_P1_P2'),TABLES/f'composition_legacy_recomputed_h{h}.csv')
 assert all(x['passed'] for x in checks),checks
 print('LEGACY_COMPOSITION_PASS',h,len(actual),max(x['max_abs_diff'] for x in checks),flush=True)
 # Reuse the exact same cell configuration and original event order.
 new=read23(VAL,h);assert np.array_equal(old.event_id,new.event_id)
 newcols=old[['event_id','day','D','driver','act_common']].copy()
 for t in tg:
  for s in ['_actual','_L0','_B1s','_FULL1s']:
   if s=='_B1s':newcols[t+s]=old[t+s].to_numpy();continue
   suf='__frozen__O23' if s=='_FULL1s' else s
   newcols[t+s]=(new['Y_cs_norm'+suf].to_numpy()-new['Y_cp_norm'+suf].to_numpy()) if t=='Y_diff_norm' else new[t+suf].to_numpy()
 # No transfer/LOO re-training. Original verdict text is not evidence for O23:
 # new output is descriptive, and old threshold labels are omitted.
 ns['readpred']=lambda *a,**kw:newcols
 saved.clear();ns['part'](h);out=saved['composition_adjusted']
 out=out[(out.layer=='FULL1s')&out.target.isin(['Y_cs_norm','Y_cs_bps'])].copy()
 out['layer']='O23';out['feature_set']='final23';out['reference']='pooled_P0_P1_P2';out['verdict']='description_only'
 for c in ['raw_r2','adjusted_r2','ci_lo','ci_hi','raw_step','adjusted_step','step_ci_lo','step_ci_hi']:
  out[c+'_pp']=out[c]*100
 savecsv(out,TABLES/f'composition_o23_h{h}.csv')
 savejson(OUT/'timing'/f'composition_h{h}.json',dict(wall_s=time.perf_counter()-t0,horizon=h,legacy_rows=len(actual),legacy_reconciliation_pass=True,new_rows=len(out),reference='original config target pooled P0+P1+P2; no other reference in original code'))
if __name__=='__main__':run([1,5][int(os.environ.get('SLURM_ARRAY_TASK_ID',sys.argv[1] if len(sys.argv)>1 else '0'))])
