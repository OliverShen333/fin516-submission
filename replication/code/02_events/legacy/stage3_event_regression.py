# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
_fin_sys.path.insert(0, str(_fin_package / "code/01_data"))
from stage_io import frame as _atomic_frame, text as _atomic_text
from stage3_period import *
from scipy.stats import chi2,norm
E=R/'derived/stage3_event_regression_v1';U=P/'event_regression';E.mkdir(parents=True,exist_ok=True);U.mkdir(parents=True,exist_ok=True)
EH=[1,5,10,30,60];SCOPES=['all','spot_dominant','perp_dominant','pre_promotion','zero_fee','post_promotion'];SX=[f's{k}' for k in range(1,6)];PX=[f'p{k}' for k in range(1,6)];COL=['intercept']+SX+PX+['d','ys','yp'];ZIDX={s:i for i,s in enumerate(COL)}
def extract():
 mo=MONTHS[int(os.environ['SLURM_ARRAY_TASK_ID'])];j=MONTHS.index(mo);cols=['clock','spot','perp'];d=pd.read_parquet(O/'features'/f'{mo}.parquet',columns=cols)
 if j:d=pd.concat([pd.read_parquet(O/'features'/f'{MONTHS[j-1]}.parquet',columns=cols).tail(300),d],ignore_index=True)
 if j+1<len(MONTHS):d=pd.concat([d,pd.read_parquet(O/'features'/f'{MONTHS[j+1]}.parquet',columns=cols).head(60)],ignore_index=True)
 clock=d.clock.to_numpy();log=np.log(d[['spot','perp']].to_numpy())*1e4;rows=[];checks=0;out=E/'events'/mo;out.mkdir(parents=True,exist_ok=True)
 for half in [2,3]:
  e=pd.read_parquet(F/f'formation_rms{half}.parquet',filters=[('month','==',mo)],columns=['event_id','start','day','driver','basis0','mu0','sigma0','spot0','perp0','sign']);ix=np.searchsorted(clock,e.start);assert np.array_equal(clock[ix],e.start)
  assert np.allclose(log[ix,0],np.log(e.spot0)*1e4,atol=1e-7);assert np.allclose(log[ix,1],np.log(e.perp0)*1e4,atol=1e-7)
  e['d']=e.basis0-e.mu0;e['D']=abs(e.d);e['z']=e.D/e.sigma0;e['regime']=np.select([e.start-1<pd.Timestamp('2022-07-08T14:00Z').timestamp(),e.start-1<pd.Timestamp('2023-03-22T00:00Z').timestamp()],['pre_promotion','zero_fee'],default='post_promotion')
  for h in EH:
   positions=ix[:,None]+np.array([-5,-4,-3,-2,-1,0,1])[None,:]*h;inside=(positions>=0)&(positions<len(clock));safe=positions.clip(0,len(clock)-1);values=log[safe];valid=np.isfinite(values).all(2)&inside
   hist=valid[:,:6].all(1);future=valid[:,6];ok=hist&future;allprice=np.isfinite(values).all(1);r=np.diff(values,axis=1);frame=e.loc[ok,['event_id','start','day','driver','regime','sign','d','D','z']].copy()
   for k in range(5):frame[SX[k]]=r[ok,4-k,0];frame[PX[k]]=r[ok,4-k,1]
   frame['ys']=r[ok,5,0];frame['yp']=r[ok,5,1];_atomic_frame(frame,'to_parquet',out/f'rms{half}_h{h}.parquet', index=False)
   for endpoint in range(7):rows.append(dict(month=mo,half=half,horizon_s=h,kind='endpoint',endpoint_offset_h=endpoint-5,catalogue=len(e),available=int(valid[:,endpoint].sum())))
   rows.append(dict(month=mo,half=half,horizon_s=h,kind='joint',endpoint_offset_h=99,catalogue=len(e),available=int(ok.sum()),history_available=int(hist.sum()),future_available=int(future.sum()),duplicate_trigger_rows=int(frame.start.duplicated().sum())))
   for k in np.random.default_rng(5531+j+half+h).choice(len(frame),min(10,len(frame)),replace=False):
    rr=frame.iloc[k];ii=int(np.searchsorted(clock,rr.start));assert np.isclose(rr.ys,log[ii+h,0]-log[ii,0],atol=1e-8)
    for lag in range(1,6):assert np.isclose(rr[SX[lag-1]],log[ii-(lag-1)*h,0]-log[ii-lag*h,0],atol=1e-8);checks+=1
    assert np.isclose(rr.d,1e4*np.log(e.set_index('event_id').loc[rr.event_id].perp0/e.set_index('event_id').loc[rr.event_id].spot0)-e.set_index('event_id').loc[rr.event_id].mu0,atol=1e-7);checks+=1
 _atomic_frame(pd.DataFrame(rows),'to_csv',E/f'coverage_{mo}.csv', index=False);_atomic_text(E/f'qc_{mo}.json',json.dumps(dict(month=mo,checks=checks,cross_month_price_padding=[300,60])));print('EXTRACT',mo,checks,flush=True)

def gram(v,days):
 a=np.zeros((ND,14,14));
 for i in range(14):
  for j in range(i,14):
   arr=np.bincount(days,weights=v[:,i]*v[:,j],minlength=ND);a[:,i,j]=arr;a[:,j,i]=arr
 return a
MI=np.array([(x.year-2020)*12+x.month-1 for x in DATES]);MDD=[np.where(MI==m)[0] for m in range(72)]
def demean(g):
 # g is a single or batched sum of month-level augmented cross-products.
 n=g[...,0,0];outer=g[..., :,0,None]*g[...,None,0,:];return g-np.divide(outer,n[...,None,None],out=np.zeros_like(outer),where=n[...,None,None]>0)
def modelcols(target,model,fe):
 own=list(range(1,6)) if target=='S' else list(range(6,11));other=list(range(6,11)) if target=='S' else list(range(1,6));x=([] if fe else [0])+own
 if model in ['B','C']:x+=other
 if model in ['C','D0']:x+=[11]
 return x
SOLVE_FALLBACKS=0
def fitG(g,x,y):
 global SOLVE_FALLBACKS
 xx=g[...,x,:][...,:,x];xy=g[...,x,y];scale=np.sqrt(np.maximum(np.diagonal(xx,axis1=-2,axis2=-1),1e-20));a=xx/scale[..., :,None]/scale[...,None,:];b=xy/scale
 try:beta=np.linalg.solve(a,b[...,None])[...,0]/scale
 except np.linalg.LinAlgError:beta=np.einsum('...ij,...j->...i',np.linalg.pinv(a,rcond=1e-12),b)/scale;SOLVE_FALLBACKS+=1
 sse=g[...,y,y]-np.sum(xy*beta,axis=-1);return beta,sse

def moments(v,days):
 day=gram(v,days);month=np.array([day[ix].sum(0) for ix in MDD]);total=day.sum(0);within=demean(month).sum(0);return day,month,total,within

def pointrows(day,month,total,within,meta,fe_opts=(False,True),model_opts=('A','B','C','D0')):
 results=[];bmap={}
 for fe in fe_opts:
  g=within if fe else total
  for target,y in [('S',12),('P',13)]:
   tss=total[y,y]-total[0,y]**2/total[0,0];within_tss=within[y,y]
   for model in model_opts:
    x=modelcols(target,model,fe);b,sse=fitG(g,x,y);r2=1-sse/tss;wr2=(1-sse/within_tss) if fe else np.nan;condition=np.linalg.cond(g[np.ix_(x,x)]/np.sqrt(np.maximum(np.diag(g)[x],1e-20))[:,None]/np.sqrt(np.maximum(np.diag(g)[x],1e-20))[None,:]);rank=int(np.linalg.matrix_rank(g[np.ix_(x,x)]))
    # Calendar-day score HAC with Bartlett lags 1..7. Month effects removed via FWL.
    dm=day[:,x,:][:,:,x];dy=day[:,x,y];scores=dy-np.einsum('dij,j->di',dm,b)
    if fe:
     means=np.divide(month[:,0,:],month[:,0,0,None],out=np.zeros((72,14)),where=month[:,0,0,None]>0);alpha=means[:,y]-means[:,x]@b;res=day[:,0,y]-day[:,0,x]@b-day[:,0,0]*alpha[MI];scores-=day[:,x,0]*alpha[MI,None];scores-=means[MI][:,x]*res[:,None]
    bread=np.linalg.pinv(g[np.ix_(x,x)],rcond=1e-12);meat=scores.T@scores
    for lag in range(1,8):cov=scores[lag:].T@scores[:-lag];meat+=(1-lag/8)*(cov+cov.T)
    vc=bread@meat@bread;se=np.sqrt(np.maximum(np.diag(vc),0));waldp=np.nan
    if model in ['B','C']:
     added=list(range(6,11)) if target=='S' else list(range(1,6));ix=[x.index(a) for a in added];bb=b[ix];vv=vc[np.ix_(ix,ix)];waldp=float(chi2.sf(bb@np.linalg.pinv(vv)@bb,5))
    row=dict(meta,target=target,month_fe=fe,model=model,n=int(total[0,0]),r2=r2,within_r2=wr2,sse=sse,tss=tss,within_tss=within_tss,condition=condition,rank=rank,predictors=len(x),other_five_wald_p=waldp,d_coef=b[x.index(11)] if 11 in x else np.nan,d_hac_se=se[x.index(11)] if 11 in x else np.nan)
    results.append(row);bmap[(fe,target,model)]=(b,x,vc)
 return results,bmap

def tasks():return [(half,h,scope) for half in [2,3] for h in EH for scope in SCOPES]
def fit():
 half,h,scope=tasks()[int(os.environ['SLURM_ARRAY_TASK_ID'])];e=pd.concat([pd.read_parquet(E/'events'/mo/f'rms{half}_h{h}.parquet') for mo in MONTHS],ignore_index=True)
 if scope in ['spot_dominant','perp_dominant']:e=e[e.driver==scope]
 elif scope!='all':e=e[e.regime==scope]
 dateix={d.strftime('%Y-%m-%d'):i for i,d in enumerate(DATES)};days=e.day.map(dateix).to_numpy(int);v=np.column_stack([np.ones(len(e)),e[SX+PX+['d','ys','yp']].to_numpy()]);assert np.isfinite(v).all();day,month,total,within=moments(v,days);meta=dict(half=half,horizon_s=h,scope=scope);rows,bmap=pointrows(day,month,total,within,meta);assert all(x['rank']==x['predictors'] for x in rows)
 out=E/'fits'/f'rms{half}_h{h}_{scope}';out.mkdir(parents=True,exist_ok=True);_atomic_frame(pd.DataFrame(rows),'to_csv',out/'models.csv', index=False);np.savez_compressed(out/'daily_moments.npz',day=day)
 coeff=[]
 for (fe,target,model),(b,x,vc) in bmap.items():
  for j,k in enumerate(x):coeff.append(dict(meta,month_fe=fe,target=target,model=model,term=COL[k],coef=b[j],hac_se=np.sqrt(max(vc[j,j],0))))
 _atomic_frame(pd.DataFrame(coeff),'to_csv',out/'coefficients.csv', index=False)
 # Exact shared block refits, including weighted month means.
 blocks=[7] if half==3 or scope!='all' else [1,7,14]
 for block in blocks:
  W=np.load(R/'derived/stage1_leadlag_v1/summary'/f'weights_b{block}.npy',mmap_mode='r');draws=[]
  for a in range(0,len(W),128):
   w=np.asarray(W[a:a+128],float);gg=(w@day.reshape(ND,-1)).reshape(len(w),14,14);ww=gg.copy()
   for ix in MDD:
    gm=(w[:,ix]@day[ix,:,0]);n=gm[:,0];ww-=np.divide(gm[:,:,None]*gm[:,None,:],n[:,None,None],out=np.zeros((len(w),14,14)),where=n[:,None,None]>0)
   vals=[]
   for fe,g in [(False,gg),(True,ww)]:
    rs={};ds={}
    for target,y in [('S',12),('P',13)]:
     tss=gg[:,y,y]-gg[:,0,y]**2/gg[:,0,0];r={}
     for model in ['A','B','C','D0']:
      x=modelcols(target,model,fe);b,sse=fitG(g,x,y);r[model]=1-sse/tss
      if model=='C':ds[target]=b[:,x.index(11)]
     rs[target]=r
     vals.extend([r['B']-r['A'],r['C']-r['B'],r['C']-r['D0'],ds[target]])
    vals.extend([(rs['S']['B']-rs['S']['A'])-(rs['P']['B']-rs['P']['A']),(rs['S']['C']-rs['S']['D0'])-(rs['P']['C']-rs['P']['D0'])])
   draws.append(np.array(vals).T)
  arr=np.vstack(draws);assert arr.shape==(9999,20) and np.isfinite(arr).all();np.save(out/f'draws_b{block}.npy',arr);print('BOOT',half,h,scope,block,flush=True)
 # Conditional d slopes and mean repair within shared D/z cells; model C with month FE.
 hetero=[]
 if scope in ['all','spot_dominant','perp_dominant']:
  cuts=json.loads((P/'scale_z/qc_rms2_h5.json').read_text())['boundaries'];cell=np.searchsorted(cuts['D'],e.D,side='right')*5+np.searchsorted(cuts['z'],e.z,side='right')
  for c in range(25):
   sel=cell==c
   if sel.sum()<100:continue
   dd,mm,tt,wi=moments(v[sel],days[sel]);rr,bb=pointrows(dd,mm,tt,wi,dict(meta,cell=c,D_bin=c//5+1,z_bin=c%5+1),fe_opts=(True,),model_opts=('C',));g=e.loc[sel]
   for row in rr:
    if row['month_fe'] and row['model']=='C':row.update(D_median=g.D.median(),z_median=g.z.median(),spot_contribution_bps=float(np.mean(g.sign*g.ys)),perp_contribution_bps=float(np.mean(-g.sign*g.yp)));hetero.append(row)
 _atomic_frame(pd.DataFrame(hetero),'to_csv',out/'heterogeneity.csv', index=False)
 # Direct residual and fixed-effect fit verification against event-level least squares.
 qc=[]
 for target,y in [('S',12),('P',13)]:
  x=modelcols(target,'C',True);xx=v[:,x].copy();yy=v[:,y].copy()
  for m in range(72):
   sel=MI[days]==m
   if sel.any():xx[sel]-=xx[sel].mean(0);yy[sel]-=yy[sel].mean()
  b=np.linalg.lstsq(xx,yy,rcond=None)[0];point=bmap[(True,target,'C')][0];assert np.allclose(b,point,rtol=1e-7,atol=1e-8);qc.append(float(np.max(abs(b-point))))
 _atomic_text(out/'validation.json',json.dumps(dict(n=len(e),direct_month_FWL_max_errors=qc,blocks=blocks,draws=9999,solve_fallback_batches=SOLVE_FALLBACKS,all_models_full_rank=True)));print('FIT DONE',half,h,scope,len(e),flush=True)
if __name__=='__main__':{'extract':extract,'fit':fit}[sys.argv[1]]()
