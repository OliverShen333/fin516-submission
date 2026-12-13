# Resolve all research inputs and outputs through the public configuration.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
"""Independent recomputation of 3 alpha points on 2020 train path (norm Y_cs h=5; bps Y_cp h=5) with naive coordinate descent + sklearn Lasso."""
from lpath import *
from sklearn.linear_model import Lasso
def naive_cd(Z,y,alpha,iters=200000,tol=1e-14):
 n,p=Z.shape;Zc=Z-Z.mean(0);yc=y-y.mean();G=Zc.T@Zc/n;c=Zc.T@yc/n;b=np.zeros(p)
 for it in range(iters):
  old=b.copy()
  for j in range(p):
   r=c[j]-G[j]@b+G[j,j]*b[j];b[j]=np.sign(r)*max(abs(r)-alpha,0)/G[j,j]
  if np.max(np.abs(b-old))<tol:break
 return b
months=DEV_MONTHS[:12];e=load(months[:9],'acc_path',True);assert max(e.month)<='2020-12';trm=months[:9];out=[]
for scale,target in [('norm','Y_cs_norm'),('bps','Y_cp_bps')]:
 X=build(e,scale=='norm',1);res,aux=analyze(e,X,trm,REPS[scale],[(5,[target])]);r=res[(5,target)];Z=aux['Z'];tr=aux['tr'];y=targets(e,5)[target];yr=clipy(y[tr]);ys=(yr-yr.mean())/yr.std()
 for ia in [r['i_1se'],r['i_min'],len(r['alphas'])//3]:
  al=float(r['alphas'][ia]);b1=r['coefs'][:,ia];b2=naive_cd(Z,ys,al);m=Lasso(alpha=al,fit_intercept=True,tol=1e-12,max_iter=200000).fit(Z,ys);b3=m.coef_
  out.append(dict(scale=scale,target=target,alpha_index=int(ia),alpha=al,max_abs_diff_naive=float(np.max(np.abs(b1-b2))),max_abs_diff_sklearnLasso=float(np.max(np.abs(b1-b3))),n_nonzero=int((b1!=0).sum()),pass_lt_1e6=bool(max(np.max(np.abs(b1-b2)),np.max(np.abs(b1-b3)))<1e-6)))
  print(out[-1],flush=True)
write_csv(pd.DataFrame(out),RESULT/'tables/acceptance_path_recompute.csv',index=False);assert all(o['pass_lt_1e6'] for o in out) or print('PATH_RECOMPUTE_FAIL')
