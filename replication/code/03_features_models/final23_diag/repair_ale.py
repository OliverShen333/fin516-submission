"""Ordered two-boundary ALE for a single interval; preserve original monthly files."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
from common import *
import joblib
def repair(frame):
 rows=[];audits=[];drop=[];models={}
 ale=frame[frame.kind=='ALE']
 for (month,target,feature),g in ale.groupby(['month','target','feature']):
  if len(g)!=1:continue
  key=(month,target)
  if key not in models:models[key]=joblib.load(OUT/'tasks'/f'{predtag(month)}_{target}_tree.joblib')
  z=models[key];j=z['names'].index(feature);lo,hi=z['grid'][0,j],z['grid'][-1,j];bg=z['background'];upper=bg[:,j]>lo
  if hi<=lo or not upper.any():
   frame.loc[g.index,['tree','ols']]=np.nan;audits.append(dict(month=month,target=target,feature=feature,status='sample support insufficient',n_upper=int(upper.sum())));continue
  x=bg[upper].copy();low=x.copy();high=x.copy();low[:,j]=lo;high[:,j]=hi;idx=z['ix'];dt=np.mean(z['model'].predict(high[:,idx])-z['model'].predict(low[:,idx]))*z['sd'];do=np.mean(high@z['beta']-low@z['beta']);ols_error=abs(do-(hi-lo)*z['beta'][j]);assert ols_error<1e-10
  fraction=np.mean(np.clip((bg[:,j]-lo)/(hi-lo),0,1));tv=np.array([-fraction*dt,(1-fraction)*dt]);ov=np.array([-fraction*do,(1-fraction)*do]);err=max(abs(tv@np.array([1-fraction,fraction])),abs(ov@np.array([1-fraction,fraction])));assert err<1e-10
  for value,t,o,n in zip([lo,hi],tv,ov,[int((~upper).sum()),int(upper.sum())]):rows.append(dict(month=month,target=target,feature=feature,kind='ALE',x=value,tree=t,ols=o,n=n))
  drop+=list(g.index);audits.append(dict(month=month,target=target,feature=feature,status='two-boundary ALE',n_upper=int(upper.sum()),n_background=len(bg),lo=lo,hi=hi,upper_fraction=fraction,delta_tree=dt,delta_ols=do,centering_error=err,ols_contrast_error=ols_error))
 result=pd.concat([frame.drop(index=drop),pd.DataFrame(rows)],ignore_index=True);return result,pd.DataFrame(audits)
