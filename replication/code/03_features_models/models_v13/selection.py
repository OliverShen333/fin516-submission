# Resolve all research inputs and outputs through the public configuration.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
from common import *
from sklearn.model_selection import TimeSeriesSplit
from concurrent.futures import ThreadPoolExecutor
def dedup(Z,prep):
 priority=['s1_1s','p1_1s']+[f'{a}{k}_1s' for k in range(2,6) for a in 'sp']+[c for c in FULL if c not in GRP['B1s']+['spot_push','perp_push','same_second_reentry']]+['same_second_reentry','spot_push','perp_push']
 priority=[c for c in dict.fromkeys(priority) if not globals().get("PRUNE_PRIORITY",False) or c in FULL];active=[c for c in priority if Z[:,prep.names.index(c)].std()>1e-12]
 constants=[c for c in FULL if c not in active];R=np.corrcoef(Z[:,[prep.names.index(c) for c in active]],rowvar=False);left=set(range(len(active)));clusters=[];keep=[]
 while left:
  seed=min(left);component={seed};front=[seed];left.remove(seed)
  while front:
   i=front.pop();neighbors={j for j in left if abs(R[i,j])>.98};left-=neighbors;component|=neighbors;front+=list(neighbors)
  ids=sorted(component);rep=active[ids[0]];keep.append(rep)
  clusters.append({'members':[active[j] for j in ids],'representative':rep,'min_abs_pair_correlation':float(np.min(np.abs(R[np.ix_(ids,ids)])))})
 return keep,clusters,constants
def select(e,months,tag):
 t0=time.perf_counter();trmonths=months[:9];vamonths=months[9:];tr=trainmask(e,trmonths);va=e.month.isin(vamonths).to_numpy();assert e.start[tr].max()+3600<=e.start[va].min()
 Xs={scale:build(e,scale=='norm',1) for scale in ['norm','bps']};As={};rows=[];union=set();fit_count=0
 for scale,X in Xs.items():
  prep=Prep().fit(X,tr);A=prep.transform(X,tr);B=prep.transform(X,va);keep,clusters,constants=dedup(A,prep);idx=prep.indices(keep,A)
  As[scale]={'representatives':keep,'clusters':clusters,'constants':constants};retained=set()
  cv=[]
  for trids,vids in TimeSeriesSplit(n_splits=3,test_size=2).split(trmonths):
   cm=[trmonths[i] for i in trids];vm=[trmonths[i] for i in vids];ctr=trainmask(e,cm);cva=e.month.isin(vm).to_numpy();cp=Prep().fit(X,ctr);C=cp.transform(X,ctr);D=cp.transform(X,cva);ci=cp.indices(keep,C);cv.append((ctr,cva,C[:,ci],D[:,ci],cp,ci))
  for h in [1,5]:
   tg=targets(e,h)
   for target in [t for t in TARGETS if t.endswith(scale)]:
    y=tg[target]
    def score(alpha):
     TRACE_CONTEXT.value={'selection':tag,'target':target,'horizon':h,'phase':'selection_cv','alpha':float(alpha)}
     errs=[]
     for ctr,cva,C,D,cp,ci in cv:
      yr=clipy(y[ctr]);mu=yr.mean();sd=yr.std() or 1.;model=traced_fit(Lasso(alpha=alpha,max_iter=3000,tol=1e-5),C[:,1:],(yr-mu)/sd);pred=model.predict(D[:,1:])*sd+mu;errs.append(np.mean((y[cva]-pred)**2))
     return np.mean(errs)
    with ThreadPoolExecutor(max_workers=2) as pool:losses=list(pool.map(score,np.logspace(-5,1,7)))
    fit_count+=21
    best=sorted(range(7),key=lambda i:(losses[i],-i))[0];alpha=float(np.logspace(-5,1,7)[best]);yr=clipy(y[tr]);mu=yr.mean();sd=yr.std() or 1.
    TRACE_CONTEXT.value={'selection':tag,'target':target,'horizon':h,'phase':'selection_final'}
    las=traced_fit(Lasso(alpha=alpha,max_iter=3000,tol=1e-5),A[:,idx[1:]],(yr-mu)/sd);fit_count+=1
    nz={prep.owners[i] for i,c in zip(idx[1:],las.coef_) if c!=0};p,_=ols(A[:,idx],yr,B[:,idx]);fit_count+=1
    for g,cols in GROUPS.items():
     gi=[i for i in idx if i==0 or prep.owners[i] not in cols];q,_=ols(A[:,gi],yr,B[:,gi]);fit_count+=1;lo,hi=delta_r2_ci(e.loc[va],y[va],p,q,h);lz=bool(nz&set(cols));retain=bool(lo>0 or lz)
     if retain:retained.add(g)
     rows.append(dict(selection=tag,scale=scale,horizon=h,target=target,group=g,delta_r2=float(np.sum((y[va]-q)**2-(y[va]-p)**2)/np.sum((y[va]-y[va].mean())**2)),ci_lo=lo,ci_hi=hi,lasso_nonzero=lz,alpha=alpha,retain=retain))
    print('SELECTION_TARGET',tag,h,target,'elapsed',round(time.perf_counter()-t0,1),flush=True)
  As[scale]['retained_groups']=sorted(retained)
  # Union across scales/legs/h is completed below.
 allgroups={r['group'] for r in rows if r['retain']}
 for v in As.values():union|=set(v['representatives'])&set(sum([GROUPS[g] for g in allgroups],[]))
 selected=[c for c in FULL if c in union];assert selected
 obj={'selection':tag,'months':months,'train_months':trmonths,'validation_months':vamonths,'features':selected,'retained_groups_union':sorted(allgroups),'rule_A':As,'fit_count':fit_count,'wall_s':time.perf_counter()-t0}
 write_json(OUT/'selection'/f'{tag}.json',obj);write_csv(pd.DataFrame(rows),OUT/'selection'/f'{tag}_groups.csv',index=False)
 return obj
if __name__=='__main__':
 e=load(DEV_MONTHS[:12],'frozen',True);obj=select(e,DEV_MONTHS[:12],'frozen');assert max(obj['months'])<='2020-12';write_json(RESULT/'features_pruned.json',obj)
 print('FROZEN_2020_ONLY_ASSERT_PASS',max(obj['months']),obj['features'],flush=True)
