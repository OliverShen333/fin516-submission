# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
from common import *
def main():
 k=int(sys.argv[1]) if len(sys.argv)>1 else int(os.environ['SLURM_ARRAY_TASK_ID']);year=2020+k;months=[m for m in DEV_MONTHS if m.startswith(str(year))];e=load(months,f'formation_{year}');f=e.formation_seconds.to_numpy();rows=[]
 row=dict(year=year,n=len(e),share_le5=np.mean(f<=5))
 row.update({f'q{int(q*100):02d}':np.quantile(f,q) for q in [0,.01,.05,.1,.25,.5,.75,.9,.95,.99,1]})
 pd.DataFrame([row]).to_csv(OUT/'tasks'/f'formation_{year}_length.csv',index=False)
 X=build(e,False,1);A=np.column_stack([np.ones(len(e)),X[GROUPS['MOMENTUM']].to_numpy()])
 for label,m in [('le5',f<=5),('gt5',f>5)]:
  for feature in ['spot_push','perp_push']:
   y=X[feature].to_numpy()[m];a=A[m];b=np.linalg.lstsq(a,y,rcond=None)[0];den=np.sum((y-y.mean())**2)
   rows.append(dict(year=year,subset=label,feature=feature,n=len(y),r2=1-np.sum((y-a@b)**2)/den,sst=den,sse=np.sum((y-a@b)**2)))
   np.savez_compressed(OUT/'tasks'/f'formation_{year}_{label}_{feature}.npz',G=a.T@a,B=a.T@y,C=y@y,sy=y.sum(),n=len(y))
 pd.DataFrame(rows).to_csv(OUT/'tasks'/f'formation_{year}_overlap.csv',index=False)
if __name__=='__main__':main()
