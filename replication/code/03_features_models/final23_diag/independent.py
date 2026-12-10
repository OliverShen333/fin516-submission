"""Two full-sample cells, plain event-level least squares; no engine import."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
from common import *
def main():
 if (RESULT/'tables/independent_two_cells.csv').exists():print('SKIP_COMPLETE_INDEPENDENT',flush=True);return
 e=load(DEV_MONTHS[:12],'independent2');tr=trainmask(e,DEV_MONTHS[:12]);reference=pd.read_csv(RESULT/'tables/w2020_attribution.csv');rows=[]
 for scale,leg in [('norm','cs'),('bps','cp')]:
  raw=build(e,scale=='norm',1);prep=Prep().fit(raw,tr);A=prep.transform(raw,tr);features=[f for f in FULL if f not in ['fund_valid','same_second_reentry']];ix=[i for i,o in enumerate(prep.owners) if i==0 or o in features];A=A[:,ix];owners=[prep.owners[i] for i in ix];y=clipy(targets(e,5)[f'Y_{leg}_{scale}'][tr]);tss=np.sum((y-y.mean())**2);beta=np.linalg.lstsq(A,y,rcond=None)[0];r2=1-np.sum((y-A@beta)**2)/tss
  for f in features:
   j=[i for i,o in enumerate(owners) if o!=f];small=A[:,j];b=np.linalg.lstsq(small,y,rcond=None)[0];u=np.sum((y-small@b)**2-(y-A@beta)**2)/tss;ref=reference[(reference.scale==scale)&(reference.target==f'Y_{leg}_{scale}')&(reference.h==5)&(reference.feature==f)].iloc[0];rows.append(dict(cell=f'W2020_h5_Y_{leg}_{scale}',feature=f,r2=r2,u=u,r2_error=abs(r2-ref.r2),u_error=abs(u-ref.u),passed=abs(r2-ref.r2)<1e-10 and abs(u-ref.u)<1e-10))
 pd.DataFrame(rows).to_csv(RESULT/'tables/independent_two_cells.csv',index=False);print('INDEPENDENT_MAX',pd.DataFrame(rows)[['r2_error','u_error']].max().to_dict(),flush=True)
if __name__=='__main__':main()
