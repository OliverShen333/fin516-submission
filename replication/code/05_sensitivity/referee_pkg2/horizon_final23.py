"""Disambiguation: current horizon figure actually reads final23 O23/K5S."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import os,sys,json,time
import numpy as np,pandas as pd
from legacy import BASE,ROOT,WORK,RESULT,previous,eventpath,read
sys.path.insert(0,str(BASE/'code/final23_models'))
import common as c
def fit(m,repair=False):
 out=WORK/('horizon_final23_repaired' if repair else 'horizon_final23')/m;out.mkdir(parents=True,exist_ok=True)
 if (out/'DONE.json').exists():return
 months=previous(m);e=pd.concat([read(eventpath(mo),columns=c.RAW) for mo in months+[m]],ignore_index=True)
 cols=['event_id']+[f'{a}{j}_h1' for a in 'sp' for j in range(1,6)]+[f'{n}_h{h}' for h in [1,5,10,30,60] for n in ['ys','yp','hist_ok']]
 lag=pd.concat([read(ROOT/'lags_v4/K5'/f'{mo}.parquet',columns=cols) for mo in months+[m]],ignore_index=True)
 e=e.merge(lag,on='event_id',validate='one_to_one');ends=e.groupby('month').start.max().to_dict()
 end=pd.Timestamp('2026-11-30 23:59:59',tz='UTC').timestamp();e=e[e.hist_ok_h1&(e.start+5<=end)].reset_index(drop=True);e.attrs['raw_month_ends']=ends
 tr=c.trainmask(e,months);te=e.month.eq(m).to_numpy();rows=[]
 for scale in ['norm','bps']:
  X=c.build(e,scale=='norm',1);p=c.Prep().fit(X,tr);A=p.transform(X,tr);B=p.transform(X,te);ix=[0]+[j for j in range(1,A.shape[1]) if A[:,j].std()>1e-12]
  for h in ([60] if repair else [1,5,10,30,60]):
   tg=c.targets(e,h)
   for leg in ['cs','cp']:
    t=f'Y_{leg}_{scale}';y=c.clipy(tg[t][tr]);pred,beta=c.ols(A[:,ix],y,B[:,ix]);q=e.loc[te,['event_id','day','start']].reset_index(drop=True);q['actual']=tg[t][te];q['prediction']=pred;q['l0']=y.mean()
    if h in [1,5]:
     ref=read(ROOT/'wf_v30_oos2026/A/signal'/f'{m}_h{h}.parquet');err=float(max(abs(pred-ref[t+'__frozen__O23'])))
     assert err<=1e-9,(m,h,t,err)
    q=q[q.start+60<=end];q.to_parquet(out/f'h{h}_{t}.parquet',index=False)
 (out/'DONE.json').write_text(json.dumps(dict(month=m,job=os.environ['SLURM_JOB_ID'])))
def summarize():
 rows=[];checks=[]
 for h in [1,5,10,30,60]:
  for scale in ['norm','bps']:
   for leg in ['cs','cp']:
    t=f'Y_{leg}_{scale}';d=pd.concat([read(WORK/'horizon_final23'/f'2026-{i:02d}'/f'h{h}_{t}.parquet') for i in range(1,12)],ignore_index=True);y=d.actual.to_numpy();p=d.prediction.to_numpy();mu=d.l0.to_numpy()
    rows.append(dict(sample='2026',horizon=h,target=t,layer='FULL1s',model='O23',feature_set='final23',qualification='K5S common h60 boundary',n=len(d),r2_train=1-np.square(y-p).sum()/np.square(y-mu).sum(),ic=np.corrcoef(y,p)[0,1]))
    if h in [1,5]:
     for i in range(1,12):
      m=f'2026-{i:02d}';new=read(WORK/'horizon_final23'/m/f'h{h}_{t}.parquet');old=read(ROOT/'wf_v30_oos2026/A/signal'/f'{m}_h{h}.parquet');z=new.merge(old,on='event_id',validate='one_to_one');assert len(z)==len(new)
      for nc,oc in [('prediction',t+'__frozen__O23'),('actual',t+'_actual'),('l0',t+'_L0')]:
       err=float(np.max(abs(z[nc]-z[oc])));checks.append(dict(check='E_final23_OOS',month=m,horizon=h,target=t,column=nc,max_abs_error=err,tolerance=1e-9,passed=err<=1e-9))
 pd.DataFrame(rows).to_csv(RESULT/'tables/E_horizon_final23_disambiguation.csv',index=False)
 pd.DataFrame(checks).to_csv(RESULT/'tables/check_E_final23_OOS.csv',index=False);assert all(r['passed'] for r in checks)
if __name__=='__main__':
 assert os.environ.get('SLURM_JOB_ID')
 if sys.argv[1]=='summary':summarize()
 else:
  for m in sys.argv[1:]:fit(m)
