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
 path=Path(_fin_config.resolve('data', 'eda/events/stage2_rms_full/conditional/all_responses.csv'));old=pd.read_csv(path);old=old.loc[(old.half==2)&(old.cut=='main')&old.group.isin(DRIVERS[:2])&old.horizon_s.isin([1,5])];put(old,TABLE/'stageIII_reference.csv')
 check=[]
 for r in old.itertuples():
  z=out.loc[(out.horizon==r.horizon_s)&(out.driver==r.group)&(out.population=='StageIII_all_available')].iloc[0]
  check.append(dict(horizon=r.horizon_s,driver=r.group,old_n=int(r.available),reconstructed_n=int(z.n),old_F=r.follower_normalized,reconstructed_F=z.F_event_ratio_mean,abs_diff=abs(r.follower_normalized-z.F_event_ratio_mean),passed=int(r.available)==int(z.n) and abs(r.follower_normalized-z.F_event_ratio_mean)<1e-9))
 put(check,TABLE/'stageIII_parity.csv');js(dict(passed=all(r['passed'] for r in check),checks=check),OUT/'stageIII_acceptance.json')
 with (OUT/'bridge_input_paths.txt').open('x') as f:f.write('\n'.join(sorted(set(paths+[str(path)])))+'\n')
 print(out.to_string(index=False),flush=True)
if __name__=='__main__':main()
