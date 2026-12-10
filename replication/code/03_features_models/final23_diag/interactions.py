# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
from common import *
import joblib
from itertools import combinations
def main():
 k=int(sys.argv[1]) if len(sys.argv)>1 else int(os.environ['SLURM_ARRAY_TASK_ID']);target=TARGETS[k];rows=[]
 pp=pd.concat([pd.read_csv(OUT/'tasks'/f'{predtag(m)}_permutation.csv') for m in MONTHS]);g=pp[(pp.target==target)&(pp.kind=='feature')].copy();g['weighted']=g.delta_r2*g.sst;p=(g.groupby('unit').weighted.sum()/g.groupby('unit').sst.sum()).sort_values(ascending=False);features=list(p.head(4).index)
 for month in MONTHS:
  z=joblib.load(OUT/'tasks'/f'{predtag(month)}_{target}_tree.joblib');model=z['model'];bg=z['background'];ix=z['ix'];sd=z['sd'];mu=z['mu'];names=z['names']
  for f,g in combinations(features,2):
   j=names.index(f);l=names.index(g);aa=np.unique(z['grid'][:,j]);bb=np.unique(z['grid'][:,l]);pdp=np.zeros((len(aa),len(bb)))
   for a,av in enumerate(aa):
    for b,bv in enumerate(bb):
     x=bg.copy();x[:,j]=av;x[:,l]=bv;pdp[a,b]=np.mean(model.predict(x[:,ix])*sd+mu)
   centered=pdp-pdp.mean();interaction=centered-centered.mean(0)[None,:]-centered.mean(1)[:,None];var=np.mean(centered**2);share=np.mean(interaction**2)/var if var>0 else np.nan
   rows.append(dict(month=month,target=target,feature1=f,feature2=g,interaction_share=share,pdp_variance=var,n_background=len(bg),grid_n1=len(aa),grid_n2=len(bb),method='two-way centered PDP residual variance / joint PDP variance'))
 pd.DataFrame(rows).to_csv(OUT/'tasks'/f'interactions_{target}.csv',index=False)
if __name__=='__main__':main()
