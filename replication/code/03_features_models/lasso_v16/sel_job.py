# Resolve all research inputs and outputs through the public configuration.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
"""task 0: 2020 selection (main + V0 + V2 extras). task k>=1: rolling window k-1 stability."""
from lpath import *
import pickle
def tsc(scale):return [t for t in TARGETS if t.endswith(scale)]
def save_res(res,path):
 with open(path,'xb') as f:pickle.dump(res,f)
def corr_clusters(Z,prep,thr):
 priority=['s1_1s','p1_1s']+[f'{a}{k}_1s' for k in range(2,6) for a in 'sp']+[c for c in FULL if c not in GRP['B1s']+['spot_push','perp_push','same_second_reentry']]+['same_second_reentry','spot_push','perp_push']
 priority=[c for c in dict.fromkeys(priority) if not globals().get("PRUNE_PRIORITY",False) or c in FULL];active=[c for c in priority if Z[:,prep.names.index(c)].std()>1e-12];R=np.corrcoef(Z[:,[prep.names.index(c) for c in active]],rowvar=False);left=set(range(len(active)));keep=[];cl=[]
 while left:
  seed=min(left);comp={seed};front=[seed];left.remove(seed)
  while front:
   i=front.pop();nb={j for j in left if abs(R[i,j])>thr};left-=nb;comp|=nb;front+=list(nb)
  ids=sorted(comp);keep.append(active[ids[0]]);cl.append({'members':[active[j] for j in ids],'representative':active[ids[0]]})
 return keep,cl
def main():
 k=int(sys.argv[1]) if len(sys.argv)>1 else int(os.environ['SLURM_ARRAY_TASK_ID']);small='--small' in sys.argv;t0=time.perf_counter();S=OUT/'sel'
 if k==0:
  months=DEV_MONTHS[:12];assert max(months)<='2020-12';e=load(months,'sel2020',True);assert e.month.max()<='2020-12'
  trm=months[:9];vam=months[9:];va=e.month.isin(vam).to_numpy();tr=trainmask(e,trm);assert e.start[tr].max()+3600<=e.start[va].min()
  out={}
  for scale in ['norm','bps']:
   X=build(e,scale=='norm',1)
   res,aux=analyze(e,X,trm,REPS[scale],[(5,tsc(scale)),(1,tsc(scale))],val_mask=va);out[('main',scale)]=res
   # extras (h=5): V0 all 36 columns incl. duplicates, V2 stricter clusters
   prep=aux['prep'];Zfull=prep.transform(X,tr);k2,cl2=corr_clusters(Zfull,prep,.90)
   allc=[c for c in FULL if Zfull[:,prep.names.index(c)].std()>1e-12]
   r0,_=analyze(e,X,trm,allc,[(5,tsc(scale))],val_mask=va);out[('V0',scale)]=r0
   r2,_=analyze(e,X,trm,k2,[(5,tsc(scale))],val_mask=va);out[('V2',scale)]=r2;out[('V2clusters',scale)]=cl2
   print('SCALE',scale,'features main',len(REPS[scale]),'V0',len(allc),'V2',len(k2),round(time.perf_counter()-t0,1),flush=True)
  save_res(out,S/'sel2020.pkl')
 else:
  w=k-1;months=DEV_MONTHS[w:w+12];assert len(months)==12 and max(months)<='2025-12' and min(months)>='2020-01'
  e=load(months,f'win{w:02d}');trm=months;out={'months':months,'purge':[]}
  for scale in ['norm','bps']:
   X=build(e,scale=='norm',1);res,aux=analyze(e,X,months,REPS[scale],[(5,tsc(scale)),(1,tsc(scale))])
   for key,r in res.items():
    out[(scale,)+key]={'alpha_1se':float(r['alphas'][r['i_1se']]),'alpha_min':float(r['alphas'][r['i_min']]),'alpha_max':r['alpha_max'],'kept':sorted(o for o,v in r['nz'].items() if v[r['i_1se']]),'kept_min':sorted(o for o,v in r['nz'].items() if v[r['i_min']]),'cv_mean':r['cv_mean'],'cv_se':r['cv_se'],'alphas':r['alphas'],'features':sorted(set(r['owners']))}
  tr=trainmask(e,months);cut=int(e.start.to_numpy()[tr].max());mend=max(e.attrs['raw_month_ends'].values())
  out['purge_evidence']={'train_latest_start':cut,'last_month_raw_end':int(mend),'gap_to_month_end_s':int(mend-cut),'n_train':int(tr.sum())};assert mend-cut>=3600
  save_res(out,S/f'win{w:02d}.pkl')
 print('DONE',k,round(time.perf_counter()-t0,1),flush=True)
if __name__=='__main__':main()
