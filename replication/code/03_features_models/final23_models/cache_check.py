# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
from fit_trees import *
def main():
 rng=np.random.default_rng(231205);X=rng.normal(size=(4000,23));y=X[:,0]+rng.normal(size=4000);B=rng.normal(size=(500,23));rows=[]
 for c in EXP:
  a=CachedHistGradientBoostingRegressor(**params(c),max_iter=10,warm_start=True);b=HistGradientBoostingRegressor(**params(c),max_iter=10,warm_start=True)
  vp=None;count=0
  for n in range(10,101,10):
   a.set_params(max_iter=n);b.set_params(max_iter=n);a.fit(X,y);b.fit(X,y)
   if vp is None:vp=np.full((len(B),1),float(a._baseline_prediction[0,0]),order='F')
   a._predict_iterations(B,a._predictors[count:],vp,False,4);count=len(a._predictors)
   err=float(max(abs(a.predict(B)-b.predict(B)).max(),abs(vp[:,0]-b.predict(B)).max()));rows.append(dict(lr=c[0],leaves=c[1],depth=c[2],iteration=n,max_abs_diff=err,passed=err<1e-9))
 write_csv(pd.DataFrame(rows),RESULT/'tables/cache_equivalence.csv',index=False);assert all(r['passed'] for r in rows)
 print('CACHE_EQUIVALENCE_PASS',max(r['max_abs_diff'] for r in rows),flush=True)
if __name__=='__main__':main()
