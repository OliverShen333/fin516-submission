# Resolve every runtime root through the public package configuration.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import analytic as _parity
"""Full evaluation and paired G23 T1 comparison for one model/horizon/leg/scale."""
from eval18 import *
from cont18 import main as continuity
from driver23 import main as drivers
OLD=OUT.parent/'wf_v23_general23'
def paired(k):
 h,a,s,m=COMB[k]
 if m!='M1':return
 key=f'h{h}_{a}_{s}';news=[]
 cols=list(dict.fromkeys(['clock','day','grid5','event','z',key+'_y',key+'_'+m,key+'_'+m+'0',f'h{h}_{a}_bps_y']))
 for mo in VAL:
  n=read(mo,cols);o=pd.read_parquet(OLD/'preds'/f'{mo}.parquet',columns=['clock',key+'_T1',key+'_T10',key+'_y'])
  assert np.array_equal(n.clock,o.clock) and _parity.matches(o[key+'_y'].to_numpy(),n[key+'_y'].to_numpy())
  n[key+'_T1']=o[key+'_T1'];n[key+'_T10']=o[key+'_T10'];news.append(n)
 p=pd.concat(news,ignore_index=True);days=np.sort(p.day.unique());W=mk.weights(len(days),h,7);rows=[]
 for sub,axis,bn,mask in groups(p):
  if not mask.any():continue
  z=p.loc[mask];arrays=[]
  for model in [m,'T1']:
   d,_=daily(z.day.to_numpy(),z[key+'_y'].to_numpy(),z[key+'_'+model].to_numpy(),z[key+'_'+model+'0'].to_numpy(),z[f'h{h}_{a}_bps_y'].to_numpy(float))
   A=np.zeros((len(days),len(mk.COLS)));A[np.searchsorted(days,d.day)]=d[mk.COLS].to_numpy(float);arrays.append(A)
  pt=[values(A.sum(0)) for A in arrays];bs=[values(W@A) for A in arrays]
  for j,metric in enumerate(mk.METRICS):
   lo,hi=np.nanquantile(bs[0][:,j]-bs[1][:,j],[.025,.975]);rows.append(dict(horizon=h,leg=a,scale=s,model=m,reference='T1',subset=sub,axis=axis,bin=bn,metric=metric,mlp=pt[0][j],reference_value=pt[1][j],diff=pt[0][j]-pt[1][j],ci_lo=lo,ci_hi=hi,n=int(mask.sum())))
 put(rows,OUT/'comparison'/f'{k}.csv')
def main(k):
 period(k);(OUT/'cont').mkdir(exist_ok=True);continuity(k);paired(k);drivers(k)
if __name__=='__main__':main(int(sys.argv[1]) if len(sys.argv)>1 else int(os.environ['SLURM_ARRAY_TASK_ID']))
