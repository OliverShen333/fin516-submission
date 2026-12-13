"""Same-source bridge between Stage III event-normalised means and pooled ratios."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
from common import *
def main():
 sums={};paths=[]
 for m in MONTHS:
  ep=ROOT/('lockbox_2025' if m.startswith('2025') else 'dev')/f'{m}.parquet';paths.append(str(ep))
  e=pd.read_parquet(ep,columns=['event_id','driver','D']+[f'h{h}_{v}' for h in [1,5] for v in ['spot_norm','perp_norm','available']])
  new,a=readmonth(m);paths.append(a['targets']);e['K5S']=e.event_id.isin(new.event_id)
  for h in [1,5]:
   for drv in DRIVERS[:2]:
    for pop,mask in [('StageIII_all_available',e.driver.eq(drv)&e[f'h{h}_available']),('StageIII_K5S_available',e.driver.eq(drv)&e.K5S&e[f'h{h}_available'])]:
     q=e.loc[mask];spot=drv=='spot_dominant';l=q[f'h{h}_'+('spot_norm' if spot else 'perp_norm')].to_numpy(float);f=q[f'h{h}_'+('perp_norm' if spot else 'spot_norm')].to_numpy(float)
     key=(h,drv,pop);v=np.array([len(q),q.D.sum(),l.sum(),f.sum(),(l*q.D).sum(),(f*q.D).sum()]);sums[key]=sums.get(key,np.zeros(6))+v
    q=new.loc[new.driver.eq(drv)];l=q[f'L{h}'].to_numpy();f=q[f'F{h}'].to_numpy();key=(h,drv,'Current_K5S_targets');v=np.array([len(q),q.D.sum(),(l/q.D).sum(),(f/q.D).sum(),l.sum(),f.sum()]);sums[key]=sums.get(key,np.zeros(6))+v
 rows=[]
 for (h,drv,pop),v in sums.items():
  n,dd,ln,fn,lb,fb=v;rows.append(dict(horizon=h,driver=drv,population=pop,n=n,sum_D=dd,L_event_ratio_mean=ln/n,F_event_ratio_mean=fn/n,L_sum_ratio=lb/dd,F_sum_ratio=fb/dd))
 out=pd.DataFrame(rows);put(out,TABLE/'stageIII_bridge.csv')
 with (OUT/'bridge_input_paths.txt').open('x') as f:f.write('\n'.join(sorted(set(paths)))+'\n')
 js(dict(production_only=True,comparison='Use an explicit external reference in the acceptance stage'),OUT/'stageIII_acceptance.json')
 print(out.to_string(index=False),flush=True)
if __name__=='__main__':main()
