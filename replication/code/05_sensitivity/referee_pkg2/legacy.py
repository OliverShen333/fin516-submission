"""Parameter-only adapters of frozen legacy fits, preserving float32 serialization."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import ast,os,sys,json,time
from pathlib import Path
import numpy as np,pandas as pd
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
def fit(m,mode,group='all'):
 dest=WORK/mode/group/m;dest.mkdir(parents=True,exist_ok=True)
 if (dest/'DONE.json').exists():return
 source={'lead':'code/driver_v8/refit.py','panel':'code/regime_v9/signal_wf_v9.py','horizon':'code/missing_v4/signal_wf_v4.py','horizon_repaired':'code/missing_v4/signal_wf_v4.py'}[mode]
 src=(BASE/source).read_text()
 lines=src.splitlines()
 lines=[('OUT=ADAPTER_OUT;OUT.mkdir(exist_ok=True)' if line.startswith('OUTDIR=') else line) for line in lines]
 if mode=='horizon_repaired':lines=[line.replace('for h in HOR','for h in sorted(set(HOR+[1]))') if line.strip().startswith('lagc=') else line for line in lines]
 src='\n'.join(lines)
 # Dates and I/O only: the legacy feature/qualification/fitting bodies stay intact.
 tree=ast.parse(src)
 class Adapt(ast.NodeTransformer):
  def visit_Assert(self,node):
   text=ast.unparse(node.test)
   return None if ('DEV_MONTHS ==' in text or '0 <= k < 60' in text or "'2025-12'" in text) else node
  def visit_Assign(self,node):
   if any(isinstance(t,ast.Name) and t.id=='k' for t in node.targets):return ast.copy_location(ast.Assign(targets=node.targets,value=ast.Constant(0)),node)
   return self.generic_visit(node)
 tree=Adapt().visit(tree)
 tree.body=[n for n in tree.body if not (isinstance(n,ast.Expr) and isinstance(n.value,ast.Call) and isinstance(n.value.func,ast.Name) and n.value.func.id=='main')]
 ns={'ADAPTER_OUT':dest}
 exec(compile(ast.fix_missing_locations(tree),source,'exec'),ns)
 months=previous(m)+[m]
 def load(cols,months):return pd.concat([read(eventpath(mo),columns=cols) for mo in months],ignore_index=True)
 ns.update(DEV_MONTHS=months,load_dev=load,HOR=([60] if mode=='horizon_repaired' else [1,5,10,30,60] if mode=='horizon' else [1,5]),ONLY=({'B1s_own','B1s'} if mode=='lead' else {'FULL1s'}),DRIVER='' if group=='all' else group)
 # Original month end is the final calendar sample month, not end of the rolling test month.
 # Earlier months have no boundary truncation; November retains the frozen sample end.
 main_src=ast.unparse(next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='main'))
 main_src=main_src.replace("pd.Period(DEV_MONTHS[-1], freq='M')", "pd.Period('2026-11' if ADAPTER_MONTH.startswith('2026') else '2025-12', freq='M')")
 ns['ADAPTER_MONTH']=m
 exec(compile(main_src,source,'exec'),ns)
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
   err=float(np.max(np.abs(a[c].to_numpy(float)-b[c].to_numpy(float))))
   checks.append(dict(month=m,mode=mode,group=group,h=h,column=c,max_abs_error=err,passed=err<=1e-9))
 pd.DataFrame(checks).to_csv(RESULT/'tables'/f'pilot_{mode}_{group}_{m}.csv',index=False)
 assert all(c['passed'] for c in checks),checks
if __name__=='__main__':
 assert os.environ.get('SLURM_JOB_ID')
 mode=sys.argv[1];m=sys.argv[2];group=sys.argv[3] if len(sys.argv)>3 else 'all'
 fit(m,mode,group)
 if m.startswith('2025'):check(m,mode,group)
