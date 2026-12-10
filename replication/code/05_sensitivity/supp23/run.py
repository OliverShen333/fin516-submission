# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
from common import *
import argparse
def audit():
 rows=[]
 for m in MONTHS:
  for rule in ['K5','K1']:
   p=ROOT/'lags_v4'/rule/f'{m}.parquet';schema=pq.read_schema(p).names
   required=[f'{n}_h{h}' for h in HS for n in ['ys','yp','hist_ok']]
   assert set(required)<=set(schema)
   rows.append(dict(month=m,rule=rule,n=pq.read_metadata(p).num_rows,all_targets_present=True))
 savecsv(rows,TABLES/'target_schema_audit.csv')
 ref=pd.read_csv(f23.RESULT/'tables/legs_metrics.csv');checks=[];points=[]
 for h in [1,5]:
  d=read23(VAL,h);assert len(d)==1587304
  sub=d[d.driver.isin(['spot_dominant','perp_dominant'])]
  for t in TARGETS:
   v=point(sub,t);scale=t.split('_')[-1];role='spot_leg' if t.startswith('Y_cs') else 'perp_leg'
   r=ref[(ref.horizon==h)&(ref.period=='ALL')&(ref.role==role)&(ref.scale==scale)&(ref.model=='O23')].iloc[0]
   for j,col in [(0,'ic'),(3,'r2_centered')]:
    delta=float(v[j]-r[col]);checks.append(dict(horizon=h,target=t,metric=col,computed=v[j],reference=r[col],abs_diff=abs(delta),n=len(sub),passed=abs(delta)<=1e-9))
   a=point(d,t);points.append(dict(horizon=h,target=t,n=len(d),ic=a[0],rank_ic=a[1],r2_train=a[2],r2_centered=a[3],sample='original_all_drivers'))
 savecsv(checks,TABLES/'original_h1_h5_reconciliation.csv');savecsv(points,TABLES/'original_h1_h5_metrics.csv')
 assert all(x['passed'] for x in checks),checks
 print('ORIGINAL_RECONCILIATION',len(checks),'PASS',max(x['abs_diff'] for x in checks),flush=True)
def main():
 init();mode=sys.argv[1]
 if mode=='pilot':
  audit();fit(0,True)
 elif mode=='cache':
  for m in MONTHS:cache(m)
 elif mode=='fit':
  k=int(os.environ['SLURM_ARRAY_TASK_ID'])
  for j in range(1+k*3,min(1+(k+1)*3,60)):fit(j)
 else:raise ValueError(mode)
if __name__=='__main__':main()
