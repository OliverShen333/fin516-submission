# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
from mlp import *
from eval_mlp import readm,sel
from sklearn.ensemble import HistGradientBoostingRegressor
import pickle
def main():
 if '--partial' in sys.argv and (RESULT/'tables/acceptance_partial.csv').exists():
  assert pd.read_csv(RESULT/'tables/acceptance_partial.csv').passed.all(),'existing partial acceptance contains failures'
  print('Existing partial acceptance evidence retained',flush=True);return
 rows=[]
 for p in sorted((OUT/'checks').glob('*_tree_acceptance.json')):
  if not p.name.startswith('pilot_'):rows+=json.loads(p.read_text())
 for p in sorted((OUT/'weights').glob('2021-01_*_tree.pkl')):
  with p.open('rb') as f:r=pickle.load(f)
  m=HistGradientBoostingRegressor(**r['model'].get_params());m.fit(r['Xtrain'],r['ytrain']);err=float(np.max(abs(m.predict(r['B'])*r['sd']+r['mu']-r['pred'])));rows.append(dict(model='T23_independent',cell=p.name,max_abs_diff=err,threshold=1e-9,passed=err<1e-9))
  # Independent numerical-feature tree traversal; no sklearn predict call.
  X=r['B'][:1024];raw=np.full(len(X),float(r['model']._baseline_prediction[0,0]))
  for predictors in r['model']._predictors:
   nodes=predictors[0].nodes;at=np.zeros(len(X),dtype=int)
   while True:
    active=np.flatnonzero(~nodes['is_leaf'][at].astype(bool))
    if not len(active):break
    ns=nodes[at[active]];assert not ns['is_categorical'].any()
    val=X[active,ns['feature_idx']];left=np.where(np.isnan(val),ns['missing_go_to_left'].astype(bool),val<=ns['num_threshold'])
    at[active]=np.where(left,ns['left'],ns['right'])
   raw+=nodes['value'][at]
  err=float(abs(raw*r['sd']+r['mu']-r['pred'][:len(X)]).max());rows.append(dict(model='T23_naive_traversal',cell=p.name,max_abs_diff=err,threshold=1e-9,passed=err<1e-9))
 for p in [OUT/'weights'/f'2021-01_h5_{s}_mse.npz' for s in ['bps','norm']]:
  z=np.load(p);pred=[];L=len(z['hidden'])+1
  for si in range(5):
   x=z['Bsub'].astype(np.float32)
   for j in range(L):
    x=np.dot(x,z[f'W{j}_s{si}'].T)+z[f'b{j}_s{si}']
    if j<L-1:x=x/(1+np.exp(-x))
   pred.append(x)
  err=float(abs(np.mean(pred,axis=0).astype(float)*z['sd']+z['mu']-z['pred_final_sub']).max());rows.append(dict(model='N23_numpy',cell=p.name,max_abs_diff=err,threshold=1e-5,passed=err<1e-5))
 for h,scale in [(5,'bps'),(1,'norm')]:
  d=sel(readm(['2021-01'],h),'combined');y=d[f'Y_cp_{scale}_actual'].to_numpy(float)
  for model in ['O23','T23','N23']:
   x=d[f'Y_cp_{scale}__frozen__{model}'].to_numpy(float);ic=np.corrcoef(x,y)[0,1];r2=1-np.sum((y-x)**2)/np.sum((y-y.mean())**2)
   from evaluate import moments,metrics
   s=np.array([np.asarray(a,float).sum() for a in moments(y,x,d[f'Y_cp_{scale}_L0'].to_numpy(float))]);m=metrics(s);err=float(max(abs(m[0]-ic),abs(m[2]-r2)));rows.append(dict(model=model+'_metrics',cell=f'{h}_{scale}',max_abs_diff=err,threshold=1e-9,passed=err<1e-9))
 if '--partial' not in sys.argv:
  leak=pd.read_csv(RESULT/'tables/leakage.csv');rows.append(dict(model='leakage',cell='all',passed=bool((leak.purge_s>=3600).all() and (leak.inner_purge_s>=3600).all())))
  temporal=True;feature_ok=len(FULL)==23
  for _,r in leak.iterrows():
   outer=ast.literal_eval(r.preprocessing_months);inner=ast.literal_eval(r.inner_preprocessing_months);val=ast.literal_eval(r.inner_validation_months)
   temporal &= len(outer)==12 and len(inner)==10 and len(val)==2 and max(outer)<r.validation_month and max(inner)<min(val) and r.validation_month not in val
   if isinstance(r.get('features'),str):feature_ok &= ast.literal_eval(r.features)==FULL
  rows.append(dict(model='training_month_order',cell='all',passed=bool(temporal)))
  rows.append(dict(model='final23_feature_whitelist',cell='all',passed=bool(feature_ok)))
 inputs=[]
 for p in (OUT/'checks').glob('inputs_*.json'):
  obj=json.loads(p.read_text());inputs+=obj['months']
 rows.append(dict(model='no_2026_inputs',cell='all',passed=bool(inputs and max(inputs)<='2025-12')))
 df=pd.DataFrame(rows);write_csv(df,RESULT/'tables'/('acceptance_partial.csv' if '--partial' in sys.argv else 'acceptance.csv'),index=False)
 print(df.to_string(index=False),flush=True)
 assert df.passed.all(),'model acceptance checks failed'
if __name__=='__main__':main()
