# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
from common import *
from engine import centered,metrics,sample,permutations,oos_sample,fit,bootstrap
import resource
FEATURES=FULL.copy()

def daily_stats(A,Y,days):
 unique=np.unique(days);G=[];B=[];C=[]
 for day in unique:
  m=days==day;a=A[m];y=Y[m];G.append(a.T@a);B.append(a.T@y);C.append(np.sum(y*y,axis=0))
 return unique,np.array(G),np.array(B),np.array(C)

def exact_check(H,b,t,groups,seed):
 rng=np.random.default_rng(seed);js=np.sort(rng.choice(len(FEATURES),10,replace=False));ix=np.where(np.isin(groups,js))[0];g=np.array([list(js).index(groups[i]) for i in ix]);h=H[np.ix_(ix,ix)];bb=b[ix];r=[]
 import math
 for mask in range(1024):
  z=np.where(np.array([(mask>>k)&1 for k in g]))[0]
  r.append(np.sum(bb[z]*(np.linalg.pinv(h[np.ix_(z,z)],rcond=1e-12)@bb[z]),axis=0)/t if len(z) else np.zeros(b.shape[1]))
 ex=np.zeros((10,b.shape[1]))
 for j in range(10):
  for mask in range(1024):
   if mask&(1<<j):continue
   k=mask.bit_count();ex[j]+=(r[mask|(1<<j)]-r[mask])/(10*math.comb(9,k))
 # Large calibration draw fixes exact-check stochastic precision without altering production draws.
 sm=sample(h,bb,t,g,permutations(10,1000000,seed)).mean(0)
 return [{'target_index':i,'exact_r2':float(r[-1][i]),'max_abs_error':float(abs(ex[:,i]-sm[:,i]).max()),'tolerance':float(.001*r[-1][i]),'pass':bool(abs(ex[:,i]-sm[:,i]).max()<.001*r[-1][i]),'permutations':1000000,'features':[FEATURES[j] for j in js]} for i in range(b.shape[1])]

def main():
 t0=time.perf_counter();smoke='--smoke' in sys.argv;k=int(sys.argv[1]) if len(sys.argv)>1 else int(os.environ['SLURM_ARRAY_TASK_ID']);tm=MONTHS[k];tag=('smoke_' if smoke else '')+tm
 months=DEV_MONTHS[k:k+12];e=load(months+[tm],tag);tr=trainmask(e,months);te=(e.month==tm).to_numpy();purge=int(e.start[te].min()-e.start[tr].max());assert purge>=3600;assert max(e.month[tr])<tm
 if smoke:
  # Bounded sample tests real preprocessing and held-out chronology before production.
  ix=np.where(tr)[0];tr[ix[5000:]]=False;ix=np.where(te)[0];te[ix[1000:]]=False
 checks=[];rows=[];oos=[];exact=[];coef=[];recon=[]
 for scale in ['norm','bps']:
  X=build(e,scale=='norm',1);prep=Prep().fit(X,tr);AA=prep.transform(X,tr);VV=prep.transform(X,te)
  # A fixed zero placeholder for a train-absent missing flag makes pooled-window
  # statistics align; it has exactly zero effect on every fitted prediction.
  names=['intercept'];owners=['intercept']
  for f in FEATURES:
   names.append(f);owners.append(f)
   if f in ['fund','fund_x_sign']:names.append('miss_'+f);owners.append(f)
  assert all(n in names or o not in FEATURES for n,o in zip(prep.names,prep.owners)), 'unexpected missing-indicator owner: register before production'
  A=np.column_stack([AA[:,prep.names.index(n)] if n in prep.names else np.zeros(len(AA)) for n in names]);V=np.column_stack([VV[:,prep.names.index(n)] if n in prep.names else np.zeros(len(VV)) for n in names]);groups=np.array([FEATURES.index(f) for f in owners[1:]])
  ts=[f'Y_{leg}_{scale}' for h in [5,1] for leg in ['cs','cp']];Y=np.column_stack([clipy(targets(e,h)[f'Y_{leg}_{scale}'][tr]) for h in [5,1] for leg in ['cs','cp']]);Z=np.column_stack([targets(e,h)[f'Y_{leg}_{scale}'][te] for h in [5,1] for leg in ['cs','cp']])
  days,Gs,Bs,Cs=daily_stats(A,Y,e.day[tr].astype(str).to_numpy());vd,Vs,Ws,Zs=daily_stats(V,Z,e.day[te].astype(str).to_numpy());G=Gs.sum(0);B=Bs.sum(0);C=Cs.sum(0);T=Vs.sum(0);W=Ws.sum(0);zz=Zs.sum(0)
  path=OUT/'tasks'/f'{tag}_{scale}.npz';assert not path.exists();np.savez_compressed(path,days=days.astype('U10'),G=Gs,B=Bs,C=Cs,vd=vd.astype('U10'),V=Vs,W=Ws,Z=Zs,owners=owners,names=names,targets=ts,groups=groups)
  r2,u,red,be=metrics(G,B,C,owners,FEATURES);H,b,den=centered(G,B,C);nperm=20000
  draws=sample(H,b,den,groups,permutations(len(FEATURES),nperm));phi=draws.mean(0);se=draws.std(0,ddof=1)/np.sqrt(nperm)
  direct=np.linalg.lstsq(A,Y,rcond=None)[0];dr=1-np.sum((Y-A@direct)**2,axis=0)/np.sum((Y-Y.mean(0))**2,axis=0)
  ci=bootstrap(Gs,Bs,Cs,owners,FEATURES,9999) if k==0 and not smoke else np.full((2,len(FEATURES),4),np.nan)
  for j,f in enumerate(FEATURES):
   keep=[i for i,o in enumerate(owners) if o!=f];bd=np.linalg.lstsq(A[:,keep],Y,rcond=None)[0];ud=dr-(1-np.sum((Y-A[:,keep]@bd)**2,axis=0)/np.sum((Y-Y.mean(0))**2,axis=0))
   for t,target in enumerate(ts):
    h=[5,5,1,1][t];rows.append(dict(window=tm,scale=scale,h=h,target=target,feature=f,phi=phi[j,t],phi_se=se[j,t],u=u[j,t],u_lo=ci[0,j,t],u_hi=ci[1,j,t],redundancy=red[j],r2=r2[t],beta=be[np.where(np.array(owners[1:])==f)[0][0],t],permutations=nperm))
    checks.append(dict(window=tm,scale=scale,h=h,target=target,feature=f,gram_ols_error=abs(r2[t]-dr[t]),u_refit_error=abs(u[j,t]-ud[t]),sum_phi_error=abs(phi[:,t].sum()-r2[t]),purge_s=purge))
  for j,name in enumerate(names[1:]):
   for t,target in enumerate(ts):coef.append(dict(window=tm,scale=scale,h=[5,5,1,1][t],target=target,term=name,owner=owners[j+1],beta=be[j,t]))
  ob=fit(G,B);sse=zz-2*np.sum(ob*W,axis=0)+np.sum(ob*(T@ob),axis=0);empty=zz-2*(B[0]/G[0,0])*W[0]+(B[0]/G[0,0])**2*T[0,0];ooss=[]
  pred=V@ob;eday=e.day[te].astype(str).to_numpy();drv=e.driver[te].to_numpy()
  for pname,(lo,hi) in {**PERIODS,'ALL':('2021-01-01','2026-01-01'),'P2':('2023-03-22','2026-01-01')}.items():
   pm=(eday>=lo)&(eday<hi)
   for driver in ['spot_dominant','perp_dominant','combined']:
    dm=pm&(np.isin(drv,['spot_dominant','perp_dominant']) if driver=='combined' else drv==driver)
    for h,offset in [(5,0),(1,2)]:
     for role in ['leading','following']:
      cs=(drv=='spot_dominant') if role=='leading' else (drv=='perp_dominant');y=np.where(cs,Z[:,offset],Z[:,offset+1])[dm];p=np.where(cs,pred[:,offset],pred[:,offset+1])[dm]
      if len(y):recon.append(dict(window=tm,h=h,scale=scale,period=pname,driver=driver,role=role,n=len(y),sy=y.sum(),yy=y@y,sse=np.sum((y-p)**2)))
  for f in FEATURES:
   ix=np.array([i for i,o in enumerate(owners) if o!=f]);bb=fit(G[np.ix_(ix,ix)],B[ix]);ooss.append(zz-2*np.sum(bb*W[ix],axis=0)+np.sum(bb*(T[np.ix_(ix,ix)]@bb),axis=0)-sse)
  ods=oos_sample(G,B,C,T,W,zz,groups,permutations(len(FEATURES),5000));op=OUT/'tasks'/f'{tag}_{scale}_oos.npz';assert not op.exists();np.savez_compressed(op,draws=ods,u_sse=np.array(ooss),sse=sse,empty=empty,den=zz-W[0]**2/T[0,0],n=T[0,0],sum_y=W[0],sum_y2=zz)
  if k==0:exact += [dict(scale=scale,**r) for r in exact_check(H,b,den,groups,20261204)]
  print('SCALE_DONE',tag,scale,'elapsed',time.perf_counter()-t0,flush=True)
 pd.DataFrame(rows).to_csv(OUT/'tasks'/f'{tag}_attrib.csv',index=False);pd.DataFrame(coef).to_csv(OUT/'tasks'/f'{tag}_coef.csv',index=False);pd.DataFrame(checks).to_csv(OUT/'checks'/f'{tag}_numerical.csv',index=False);write_json(OUT/'checks'/f'{tag}_exact.json',exact)
 pd.DataFrame(recon).to_csv(OUT/'tasks'/f'{tag}_m0_scopes.csv',index=False)
 write_json(OUT/'timing'/f'{tag}.json',dict(wall_s=time.perf_counter()-t0,rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,purge_s=purge,months=months,validation=tm))
 print('DONE',tag,time.perf_counter()-t0,flush=True)
if __name__=='__main__':main()
