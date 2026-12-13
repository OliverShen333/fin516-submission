# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
_fin_sys.path.insert(0, str(_fin_package / "code/01_data"))
from stage_io import frame as _atomic_frame, text as _atomic_text
from stage3_event_regression import *
from threadpoolctl import threadpool_limits
J=R/'derived/stage3_event_features_v1';A=P/'event_features';J.mkdir(parents=True,exist_ok=True);A.mkdir(parents=True,exist_ok=True)
PC=['event_id','pre_vol_bps','pre_spot_quote_per_second','pre_perp_quote_per_second','pre_spot_imbalance','pre_perp_imbalance']
CN=['log_pre_vol','log_activity_common','log_activity_ratio','spot_pressure','perp_pressure']
MODELS=['M0','M1','M2','M3','M4','M2own','M3own','M4own']

RANK_STATS={'matrix_fits':0,'rank_deficient_fits':0,'masked_zero_directions':0}
# Rank-revealing weighted OLS. Month demeaning can leave roundoff in directions
# absent in a resample (rare missing flags or fee transition intercepts).
# Mask such directions before scaling, then use a symmetric spectral inverse.
def fitG(g,x,y):
 xx=g[...,x,:][...,:,x];xy=g[...,x,y];diag=np.diagonal(xx,axis1=-2,axis2=-1);tol=np.maximum(1e-12,np.max(abs(diag),axis=-1,keepdims=True)*1e-12);active=diag>tol;scale=np.where(active,np.sqrt(np.maximum(diag,0)),1.);a=xx/scale[..., :,None]/scale[...,None,:];a=np.where(active[..., :,None]&active[...,None,:],a,0.);a=.5*(a+np.swapaxes(a,-1,-2));b=np.where(active,xy/scale,0.);eigen,q=np.linalg.eigh(a);cut=np.max(eigen,axis=-1,keepdims=True)*1e-10;project=np.einsum('...ji,...j->...i',q,b);project=np.divide(project,eigen,out=np.zeros_like(project),where=eigen>cut);beta=np.einsum('...ij,...j->...i',q,project)/scale;RANK_STATS['matrix_fits']+=int(np.size(eigen)//len(x));RANK_STATS['rank_deficient_fits']+=int(np.sum(np.sum(eigen>cut,axis=-1)<len(x)));RANK_STATS['masked_zero_directions']+=int(np.sum(~active));sse=g[...,y,y]-np.sum(xy*beta,axis=-1);return beta,sse
def transform(e):
 s=np.log1p(e.pre_spot_quote_per_second.to_numpy());p=np.log1p(e.pre_perp_quote_per_second.to_numpy())
 return np.column_stack([np.log1p(e.pre_vol_bps),.5*(s+p),p-s,e.pre_spot_imbalance,e.pre_perp_imbalance])
def prepare():
 e=pd.read_parquet(K/'events_rms2.parquet',columns=PC+['initial_deviation_bps','sigma0']);x=transform(e);med=np.nanmedian(x,axis=0);bad=~np.isfinite(x);filled=np.where(bad,med[None,:],x);sd=filled.std(0);assert np.all(sd>0)
 meta=dict(continuous=CN,median=med.tolist(),mean=filled.mean(0).tolist(),sd=sd.tolist(),missing_flags=[CN[k] for k in range(5) if bad[:,k].any()],missing_counts=bad.sum(0).tolist(),bounds={key:np.quantile(values,np.arange(1,5)/5).tolist() for key,values in [('D',e.initial_deviation_bps),('z',e.initial_deviation_bps/e.sigma0)]});_atomic_text(J/'feature_reference.json',json.dumps(meta,indent=2));print('PREPARED',meta,flush=True)
def load(half,h):
 e=pd.concat([pd.read_parquet(E/'events'/mo/f'rms{half}_h{h}.parquet') for mo in MONTHS],ignore_index=True);p=pd.read_parquet(K/f'events_rms{half}.parquet',columns=PC);e=e.merge(p,on='event_id',how='left',validate='one_to_one');ref=json.load(open(J/'feature_reference.json'));raw=transform(e);bad=~np.isfinite(raw);c=(np.where(bad,ref['median'],raw)-ref['mean'])/ref['sd'];cell=np.searchsorted(ref['bounds']['D'],e.D,side='right')*5+np.searchsorted(ref['bounds']['z'],e.z,side='right')
 # Cell0 and perp-driver are the reference categories.
 fn=[f'Dz_{k}' for k in range(1,25)]+['driver_spot','driver_balanced','sign']+CN+['missing_'+x for x in ref['missing_flags']];f=np.column_stack([(cell==k).astype(float) for k in range(1,25)]+[(e.driver=='spot_dominant').astype(float),(e.driver=='balanced').astype(float),e.sign]+[c[:,k] for k in range(5)]+[bad[:,CN.index(x)].astype(float) for x in ref['missing_flags']]);fees=np.column_stack([e.regime=='zero_fee',e.regime=='post_promotion']).astype(float)
 names=['intercept']+SX+PX+['d']+fn+['d_x_'+s for s in fn]+['fee_zero','fee_post','d_x_fee_zero','d_x_fee_post'];v=np.column_stack([np.ones(len(e)),e[SX+PX+['d']].to_numpy(),f,e.d.to_numpy()[:,None]*f,fees,e.d.to_numpy()[:,None]*fees,e[['ys','yp']].to_numpy()]);assert np.isfinite(v).all();dateix={d.strftime('%Y-%m-%d'):i for i,d in enumerate(DATES)};days=e.day.map(dateix).to_numpy(int);assert np.all(np.diff(days)>=0)
 return e,v,days,names,fn,f,fees,bad

def indices(names,target,model,fe=True):
 own=SX if target=='S' else PX;other=PX if target=='S' else SX;lst=([] if fe else ['intercept'])+own
 if model not in ['M0','M2own','M3own','M4own']:lst+=other
 lst+=['d'];extras=[x for x in names[12:] if not x.startswith('d_x_') and not x.startswith('fee_')];inter=[x for x in names if x.startswith('d_x_') and not x.startswith('d_x_fee')]
 if model in ['M2','M3','M4','M2own','M3own','M4own']:lst+=extras
 if model in ['M3','M4','M3own','M4own']:lst+=inter
 if model in ['M4','M4own']:lst+=['fee_zero','fee_post','d_x_fee_zero','d_x_fee_post']
 return [names.index(x) for x in lst]
def daygram(v,days):
 n=v.shape[1];out=np.zeros((ND,n,n));starts=np.r_[0,np.flatnonzero(np.diff(days))+1,len(days)]
 with threadpool_limits(limits=1):
  for a,b in zip(starts[:-1],starts[1:]):out[days[a]]=v[a:b].T@v[a:b]
 return out

def point():
 half,h=[(a,b) for a in [2,3] for b in EH][int(os.environ['SLURM_ARRAY_TASK_ID'])];e,v,days,names,fn,f,fees,bad=load(half,h);day=daygram(v,days);month=np.array([day[ix].sum(0) for ix in MDD]);total=day.sum(0);within=demean(month).sum(0);n=len(names);rows=[];coeff=[];spec=[];covariance=[];scoresqc=[]
 # Remove only identically zero feature directions after month demeaning.
 inactive=[k for k in range(12,n) if within[k,k]<=1e-12*max(total[k,k],1)];dropped=[names[k] for k in inactive]
 for fe in [True,False]:
  g=within if fe else total
  for target,y in [('S',n),('P',n+1)]:
   for model in MODELS:
    ix=[k for k in indices(names,target,model,fe) if k not in inactive];b,sse=fitG(g,ix,y);xx=g[np.ix_(ix,ix)];scale=np.sqrt(np.diag(xx));scaled=xx/scale[:,None]/scale[None,:];rank=np.linalg.matrix_rank(scaled,tol=1e-10);assert rank==len(ix),(half,h,model,target,dropped,np.linalg.eigvalsh(scaled)[:3]);tss=total[y,y]-total[0,y]**2/total[0,0];r2=1-sse/tss
    means=np.divide(month[:,0,:],month[:,0,0,None],out=np.zeros((72,n+2)),where=month[:,0,0,None]>0);dy=day[:,ix,y];dm=day[:,ix,:][:,:,ix];score=dy-np.einsum('dij,j->di',dm,b)
    if fe:
     alpha=means[:,y]-means[:,ix]@b;res=day[:,0,y]-day[:,0,ix]@b-day[:,0,0]*alpha[MI];score-=day[:,ix,0]*alpha[MI,None]+means[MI][:,ix]*res[:,None]
    else:alpha=np.zeros(72)
    meat=score.T@score
    for lag in range(1,8):cc=score[lag:].T@score[:-lag];meat+=(1-lag/8)*(cc+cc.T)
    bread=np.linalg.inv(scaled)/scale[:,None]/scale[None,:];vc=bread@meat@bread;se=np.sqrt(np.maximum(np.diag(vc),0));row=dict(half=half,horizon_s=h,month_fe=fe,target=target,model=model,n=len(e),predictors=len(ix),rank=int(rank),condition=float(np.linalg.cond(scaled)),r2=float(r2),within_r2=float(1-sse/within[y,y]) if fe else np.nan,sse=float(sse),tss=float(tss),mean_y=float(e.ys.mean() if target=='S' else e.yp.mean()),sd_y=np.sqrt(tss/len(e)),sd_fitted=np.sqrt(max(tss-sse,0)/len(e)),sd_residual=np.sqrt(sse/len(e)))
    # HAC7 block Wald tests for the newly entered block and conditional other lags.
    tests={}
    if model in ['M1','M2','M3','M4']:
     terms=(PX if target=='S' else SX);jj=[ix.index(names.index(x)) for x in terms];tests['other_five']=jj
    if model=='M2':tests['event_main']=[j for j,k in enumerate(ix) if k>=12]
    if model=='M3':tests['event_d_interactions']=[j for j,k in enumerate(ix) if names[k].startswith('d_x_')]
    if model=='M4':tests['fee_d_interactions']=[ix.index(names.index(x)) for x in ['d_x_fee_zero','d_x_fee_post']]
    for label,jj in tests.items():vv=vc[np.ix_(jj,jj)];stat=float(b[jj]@np.linalg.pinv(vv,rcond=1e-10)@b[jj]);row[label+'_wald_p']=float(chi2.sf(max(stat,0),len(jj)))
    rows.append(row)
    for j,k in enumerate(ix):coeff.append(dict(half=half,horizon_s=h,month_fe=fe,target=target,model=model,term=names[k],coef=b[j],hac_se=se[j]))
    if fe:spec.append(dict(target=target,model=model,x=ix))
    if fe and model=='M4':
     # Direct event-level demeaned QR independently checks the full fit.
     xv=v[:,ix].copy();yy=v[:,y].copy()
     for mo,di in enumerate(MDD):
      sel=MI[days]==mo
      if sel.any():xv[sel]-=means[mo,ix];yy[sel]-=means[mo,y]
     qb=np.linalg.lstsq(xv,yy,rcond=None)[0];assert np.allclose(qb,b,rtol=1e-6,atol=1e-7);scoresqc.append(float(max(abs(qb-b))))
 # Exact original model replication (same eligibility and future return).
 old=pd.read_csv(E/'fits'/f'rms{half}_h{h}_all/models.csv');repchecks=0
 for row in rows:
  if row['model'] not in ['M0','M1']:continue
  oldm='D0' if row['model']=='M0' else 'C';z=old[(old.target==row['target'])&(old.month_fe==row['month_fe'])&(old.model==oldm)].iloc[0];assert row['n']==z.n and abs(row['r2']-z.r2)<1e-9;repchecks+=1
 out=J/f'rms{half}_h{h}';out.mkdir(parents=True,exist_ok=True);_atomic_frame(pd.DataFrame(rows),'to_csv',out/'models.csv', index=False);_atomic_frame(pd.DataFrame(coeff),'to_csv',out/'coefficients.csv', index=False);np.save(out/'day.npy',day);_atomic_text(out/'spec.json',json.dumps(dict(names=names,spec=spec,half=half,h=h,n=len(e),dropped=dropped,fn=fn),indent=2))
 # Fixed reference profiles: same D/z/activity/pressure distribution, selected driver and fee labels.
 profiles=[];fm=f.mean(0)
 for k,name in enumerate(fn):
  if name.startswith('missing_'):fm[k]=0.
 fmean=dict(zip(fn,fm));feeavg=fees.mean(0)
 def addprofile(label,ff,fee):
  vec=np.zeros(n);vec[names.index('d')]=1
  for name,val in zip(fn,ff):vec[names.index('d_x_'+name)]=val
  vec[names.index('d_x_fee_zero')]=fee[0];vec[names.index('d_x_fee_post')]=fee[1];profiles.append(dict(label=label,vector=vec.tolist()))
 addprofile('overall',fm,feeavg)
 for driver in ['spot','perp','balanced']:
  ff=fm.copy();ff[fn.index('driver_spot')]=driver=='spot';ff[fn.index('driver_balanced')]=driver=='balanced'
  for fee,values in [('before',[0,0]),('zero',[1,0]),('after',[0,1])]:addprofile(driver+'_'+fee,ff,values)
 for c in range(25):
  ff=fm.copy()
  for k in range(1,25):ff[fn.index('Dz_'+str(k))]=k==c
  addprofile('Dz_'+str(c),ff,feeavg)
 _atomic_text(out/'profiles.json',json.dumps(profiles));_atomic_text(out/'validation.json',json.dumps(dict(half=half,horizon=h,n=len(e),missing_counts=bad.sum(0).tolist(),inactive=dropped,full_QR_errors=scoresqc,replication_checks=repchecks),indent=2));print('POINT',half,h,len(e),n,dropped,flush=True)

def bootspecs():return [(a,h,b) for a in [2,3] for h in EH for b in ([1,7,14] if a==2 else [7])]
def bootstrap():
 half,h,block=bootspecs()[int(os.environ['SLURM_ARRAY_TASK_ID'])];out=J/f'rms{half}_h{h}';meta=json.load(open(out/'spec.json'));day=np.load(out/'day.npy',mmap_mode='r');names=meta['names'];n=len(names);pr=json.load(open(out/'profiles.json'));pv=np.array([p['vector'] for p in pr]);W=np.load(R/'derived/stage1_leadlag_v1/summary'/f'weights_b{block}.npy',mmap_mode='r');metrics=[];gammas=[]
 for a in range(0,9999,64):
  w=np.asarray(W[a:a+64],float);g=(w@day.reshape(ND,-1)).reshape(len(w),n+2,n+2);raw=g.copy()
  for di in MDD:
   sm=w[:,di]@day[di,:,0];den=sm[:,0];g-=np.divide(sm[:,:,None]*sm[:,None,:],den[:,None,None],out=np.zeros_like(g),where=den[:,None,None]>0)
  vals=[];slopes=[]
  for sp in meta['spec']:
   y=n+(sp['target']=='P');ix=sp['x'];b,sse=fitG(g,ix,y);tss=raw[:,y,y]-raw[:,0,y]**2/raw[:,0,0];vals.append(1-sse/tss)
   if sp['model']=='M4':slopes.append(b@pv[:,ix].T)
  metrics.append(np.array(vals).T);gammas.append(np.stack(slopes,axis=1))
 rr=np.vstack(metrics);gg=np.concatenate(gammas);assert np.isfinite(rr).all() and np.isfinite(gg).all();np.savez_compressed(out/f'bootstrap_b{block}.npz',r2=rr,gamma=gg);_atomic_text(out/f'solver_b{block}.json',json.dumps(RANK_STATS,indent=2));print('BOOT',half,h,block,rr.shape,gg.shape,flush=True)
if __name__=='__main__':{'prepare':prepare,'point':point,'bootstrap':bootstrap}[sys.argv[1]]()
