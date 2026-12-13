# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
_fin_sys.path.insert(0, str(_fin_package / "code/01_data"))
from stage_io import frame as _atomic_frame, text as _atomic_text
from stage3_formation import *
from scipy import sparse
C=R/'derived/stage3_conditional_v1';T=P/'conditional';C.mkdir(parents=True,exist_ok=True);T.mkdir(parents=True,exist_ok=True)
DATES=pd.date_range('2020-01-01','2025-12-31');ND=len(DATES);GROUPS=['spot_dominant','perp_dominant','balanced'];CUTS=['main','cut60','cut75','formation_continuous','response_continuous','both_continuous'];SPECS=[(2,1),(2,7),(2,14),(3,7)]
M=['spot_normalized','perp_normalized','total_normalized','absolute_distance_reduction','terminal_inside','follower_normalized','initiator_normalized','follower_minus_initiator','follower_only_repair','initiator_only_repair','joint_repair','net_widen','flat','unresolved','spot_only_repair','perp_only_repair','spot_exceeds_perp','follower_exceeds_initiator','closer']
def driver(q,cut):return np.where(q>=cut,'spot_dominant',np.where(q<=1-cut,'perp_dominant','balanced'))
def monthly():
 mo=MONTHS[int(os.environ['SLURM_ARRAY_TASK_ID'])];j=MONTHS.index(mo);out=C/mo;out.mkdir(parents=True,exist_ok=True);daily=[];survival=[];summary=[];checks=0;old_continuity_differences=0
 d=pd.read_parquet(O/'features'/(mo+'.parquet'),columns=['clock','basis'])
 if j+1<len(MONTHS):d=pd.concat([d,pd.read_parquet(O/'features'/(MONTHS[j+1]+'.parquet'),columns=['clock','basis']).iloc[:3600]],ignore_index=True)
 clock=d.clock.to_numpy();valid=np.isfinite(d.basis.to_numpy());nextbad=np.minimum.accumulate(np.where(~valid,np.arange(len(d)),len(d))[::-1])[::-1];del d
 for half in [2,3]:
  cols=['event_id','day','start','driver','spot_positive_share','formation_has_gap','sign'];e=pd.read_parquet(F/f'formation_rms{half}.parquet',columns=cols,filters=[('month','==',mo)]).sort_values('start').set_index('event_id');assert e.index.is_unique;ix=np.searchsorted(clock,e.start.to_numpy());base=e.driver.to_numpy();ixday=e.day.to_numpy();q=e.spot_positive_share.to_numpy();g60=driver(q,.6);g75=driver(q,.75);noform=~e.formation_has_gap.to_numpy();groups={'main':base,'cut60':g60,'cut75':g75,'formation_continuous':base,'response_continuous':base,'both_continuous':base}
  s=pd.read_parquet(O/'outcomes'/mo/f'survival_rms{half}.parquet').set_index('event_id').reindex(e.index);assert s.duration.notna().all()
  for cut in ['main','cut60','cut75','formation_continuous']:
   mask=noform if cut=='formation_continuous' else np.ones(len(e),bool);f=pd.DataFrame(dict(day=ixday,group=groups[cut],duration=s.duration.to_numpy(int),hit=s.hit.to_numpy(int),reason=s.reason.to_numpy(),n=1));f=f[mask];z=f.groupby(['day','group','duration','hit','reason'],observed=True)['n'].sum().reset_index();z['half']=half;z['cut']=cut;survival.append(z)
  for h in HORIZONS:
   r=pd.read_parquet(O/'outcomes'/mo/f'rms{half}_h{h}.parquet').set_index('event_id').reindex(e.index);assert r.available.notna().all();ok=r.available.to_numpy(bool);cs=r.spot_normalized.to_numpy();cp=r.perp_normalized.to_numpy();total=cs+cp;eps=1e-10
   s_pos=cs>eps;p_pos=cp>eps;netpos=total>eps;joint=s_pos&p_pos;spotonly=netpos&s_pos&~p_pos;perponly=netpos&p_pos&~s_pos;widen=total< -eps;flat=abs(total)<=eps;unresolved=~(joint|spotonly|perponly|widen|flat)
   assert np.all((joint.astype(int)+spotonly+perponly+widen+flat+unresolved)[ok]==1);checks+=1
   vals={m:r[m].to_numpy() for m in ['spot_normalized','perp_normalized','total_normalized','absolute_distance_reduction','terminal_inside','closer']};vals.update(joint_repair=joint.astype(float),net_widen=widen.astype(float),flat=flat.astype(float),unresolved=unresolved.astype(float),spot_only_repair=spotonly.astype(float),perp_only_repair=perponly.astype(float),spot_exceeds_perp=(cs>cp+eps).astype(float))
   isc=base=='spot_dominant';balanced=base=='balanced';follow=np.where(isc,cp,cs);own=np.where(isc,cs,cp);vals.update(follower_normalized=follow,initiator_normalized=own,follower_minus_initiator=follow-own,follower_only_repair=np.where(isc,perponly,spotonly).astype(float),initiator_only_repair=np.where(isc,spotonly,perponly).astype(float),follower_exceeds_initiator=(follow>own+eps).astype(float))
   dest=ix+h;continuous=(dest<len(clock))&(nextbad[ix]>dest);old_continuity_differences+=int(np.sum(r.continuous.to_numpy(bool)!=continuous))
   # Explicit direct scan of whole future paths for fixed random event origins.
   if h in [1,60,3600]:
    for k in np.random.default_rng(123+j+h+half).choice(len(e),min(10,len(e)),replace=False):assert continuous[k]==bool(dest[k]<len(clock) and valid[ix[k]:dest[k]+1].all());checks+=1
   for cut in CUTS:
    subset=np.ones(len(e),bool)
    if cut in ['formation_continuous','both_continuous']:subset&=noform
    if cut in ['response_continuous','both_continuous']:subset&=continuous
    g=groups[cut];is_spot=g=='spot_dominant';is_bal=g=='balanced';follow=np.where(is_spot,cp,cs);own=np.where(is_spot,cs,cp)
    v=dict(vals);v.update(follower_normalized=follow,initiator_normalized=own,follower_minus_initiator=follow-own,follower_only_repair=np.where(is_spot,perponly,spotonly).astype(float),initiator_only_repair=np.where(is_spot,spotonly,perponly).astype(float),follower_exceeds_initiator=(follow>own+eps).astype(float))
    f=pd.DataFrame(dict(day=ixday,group=g,catalogue=np.ones(len(e),int),selected=subset.astype(int),available=(subset&ok).astype(int)))
    for m in M:f[m]=np.where(subset&ok,v[m],0.)
    z=f.groupby(['day','group'],observed=True).sum().reset_index();z['half']=half;z['cut']=cut;z['horizon_s']=int(h);daily.append(z)
    for group in GROUPS:
     a=subset&ok&(g==group);b=g==group;row=dict(month=mo,half=half,cut=cut,horizon_s=int(h),group=group,catalogue=int(b.sum()),selected=int((subset&b).sum()),available=int(a.sum()))
     for m in M:row[m]=float(np.mean(v[m][a])) if a.any() else np.nan
     summary.append(row)
  print('CONDITIONAL',mo,half,len(e),flush=True)
 _atomic_frame(pd.concat(daily,ignore_index=True),'to_parquet',out/'daily.parquet', index=False);_atomic_frame(pd.concat(survival,ignore_index=True),'to_parquet',out/'survival.parquet', index=False);_atomic_frame(pd.DataFrame(summary),'to_csv',out/'summary.csv', index=False);_atomic_text(out/'validation.json',json.dumps(dict(month=mo,checks=checks,whole_response_interval_continuity_recomputed=True,previous_active_event_only_flags_differ=old_continuity_differences),indent=2))

def aggregate():
 daily=pd.concat([pd.read_parquet(C/mo/'daily.parquet') for mo in MONTHS],ignore_index=True);_atomic_frame(daily,'to_parquet',C/'daily.parquet', index=False);surv=pd.concat([pd.read_parquet(C/mo/'survival.parquet') for mo in MONTHS],ignore_index=True);_atomic_frame(surv,'to_parquet',C/'survival.parquet', index=False)
 for freq in ['all','annual','monthly']:
  z=daily.copy();keys=['half','cut','group','horizon_s']
  if freq=='annual':z['year']=z.day.str[:4];keys.insert(0,'year')
  if freq=='monthly':z['month']=z.day.str[:7];keys.insert(0,'month')
  sums=z.groupby(keys).sum(numeric_only=True).reset_index()
  for m in M:sums[m]/=sums.available
  for m in ['follower_normalized','initiator_normalized','follower_minus_initiator','follower_only_repair','initiator_only_repair','follower_exceeds_initiator']:sums.loc[sums.group=='balanced',m]=np.nan
  sums['endpoint_coverage_pct']=100*sums.available/sums.catalogue;_atomic_frame(sums,'to_csv',T/f'{freq}_responses.csv', index=False)
 # Main-cut sum of all groups must reproduce the original all-event estimates.
 checks=0
 for half in [2,3]:
  z=daily[(daily.half==half)&(daily.cut=='main')].groupby('horizon_s').sum(numeric_only=True);ref=pd.concat([pd.read_parquet(O/'outcomes'/mo/'daily_sums.parquet') for mo in MONTHS]);ref=ref[(ref.half==half)&(ref.group=='all')].groupby('horizon_s').sum(numeric_only=True)
  assert np.array_equal(z.available.to_numpy(),ref.available.to_numpy());checks+=1
  for m in ['spot_normalized','perp_normalized','total_normalized','absolute_distance_reduction','terminal_inside','closer']:assert np.allclose(z[m],ref[m],atol=1e-6);checks+=1
 v=[json.loads((C/mo/'validation.json').read_text()) for mo in MONTHS];_atomic_text(T/'validation.json',json.dumps(dict(status='computed; inference pending',months=72,monthly_qc_checks=sum(x['checks'] for x in v),overall_reconciliations=checks,old_continuity_flags_differ=sum(x['previous_active_event_only_flags_differ'] for x in v)),indent=2));print('AGGREGATED',len(daily),len(surv),checks,flush=True)

def km(c,f):
 risk=np.cumsum(c[:,::-1],axis=1)[:,::-1];haz=np.divide(f,risk,out=np.zeros_like(f,dtype=float),where=risk>0);return 1-np.cumprod(1-haz,axis=1)
def holm(p):
 ix=np.argsort(p);a=np.minimum(1,np.maximum.accumulate((len(p)-np.arange(len(p)))*p[ix]));out=np.empty(len(p));out[ix]=a;return out

def infer():
 half,block=SPECS[int(os.environ['SLURM_ARRAY_TASK_ID'])];data=pd.read_parquet(C/'daily.parquet',filters=[('half','==',half),('cut','==','main')]);sv=pd.read_parquet(C/'survival.parquet',filters=[('half','==',half),('cut','==','main')]);W=np.load(R/f'derived/stage1_leadlag_v1/summary/weights_b{block}.npy',mmap_mode='r');assert len(W)==9999;rows=[];kmrows=[];summaries=[];contrast={}
 for group in GROUPS:
  z=data[data.group==group].set_index(['day','horizon_s']);ix=pd.MultiIndex.from_product([DATES.strftime('%Y-%m-%d'),HORIZONS],names=['day','horizon_s']);z=z.reindex(ix,fill_value=0);v=z[['available']+M].to_numpy().reshape(ND,len(HORIZONS),-1);num=v[:,:,1:].reshape(ND,-1);den=v[:,:,0];tot=v.sum(0);point=tot[:,1:]/tot[:,0,None];draw=np.empty((len(W),len(HORIZONS),len(M)))
  for a in range(0,len(W),250):
   w=np.asarray(W[a:a+250],float);dd=w@den;draw[a:a+len(w)]=(w@num).reshape(len(w),len(HORIZONS),len(M))/dd[:,:,None]
  contrast[group]=dict(spot=draw[:,:,M.index('spot_normalized')],spot_point=point[:,M.index('spot_normalized')])
  for j,h in enumerate(HORIZONS):
   for k,m in enumerate(M):
    if group=='balanced' and m in ['follower_normalized','initiator_normalized','follower_minus_initiator','follower_only_repair','initiator_only_repair','follower_exceeds_initiator']:continue
    vals=draw[:,j,k];lo,hi=np.quantile(vals,[.025,.975]);p=(1+sum(abs(vals-point[j,k])>=abs(point[j,k])))/(1+len(vals));rows.append(dict(half=half,block_days=block,group=group,horizon_s=int(h),metric=m,point=point[j,k],low95=lo,high95=hi,p_centered=p,available=int(tot[j,0]),valid_draws=len(vals)))
  surv=sv[sv.group==group];day=pd.to_datetime(surv.day).map({d:i for i,d in enumerate(DATES)}).to_numpy(int);dur=surv.duration.to_numpy(int);nn=surv.n.to_numpy(int);hits=nn*surv.hit.to_numpy(int);cc=sparse.coo_matrix((nn,(day,dur)),shape=(ND,3601)).tocsr();ff=sparse.coo_matrix((hits,(day,dur)),shape=(ND,3601)).tocsr();pc=km(np.asarray(cc.sum(0)),np.asarray(ff.sum(0)))[0];passdraw=np.empty((len(W),len(HORIZONS)))
  for a in range(0,len(W),250):
   w=np.asarray(W[a:a+250],float);c=cc.T.dot(w.T).T;f=ff.T.dot(w.T).T;passdraw[a:a+len(w)]=km(c,f)[:,HORIZONS]
  for j,h in enumerate(HORIZONS):
   lo,hi=np.quantile(passdraw[:,j],[.025,.975]);rows.append(dict(half=half,block_days=block,group=group,horizon_s=int(h),metric='strict_KM_repair_probability',point=pc[h],low95=lo,high95=hi,p_centered=np.nan,available=int(nn.sum()),valid_draws=len(W)))
  if block==7:
   for t,y in enumerate(pc):kmrows.append(dict(half=half,group=group,seconds=t,repair_probability=y))
   med=np.flatnonzero(pc>=.5);summaries.append(dict(half=half,group=group,events=int(nn.sum()),repairs_before_gap=int(hits.sum()),price_gap_censored=int(surv.loc[surv.reason=='price_gap','n'].sum()),administrative=int(surv.loc[surv.reason=='administrative','n'].sum()),median_seconds=int(med[0]) if len(med) else None))
  print('INFER GROUP',half,block,group,flush=True)
 for j,h in enumerate(HORIZONS):
  vals=contrast['perp_dominant']['spot'][:,j]-contrast['spot_dominant']['spot'][:,j];point=contrast['perp_dominant']['spot_point'][j]-contrast['spot_dominant']['spot_point'][j];lo,hi=np.quantile(vals,[.025,.975]);p=(1+sum(abs(vals-point)>=abs(point)))/(1+len(vals));rows.append(dict(half=half,block_days=block,group='perp_vs_spot_driver',horizon_s=int(h),metric='spot_contribution_group_difference',point=point,low95=lo,high95=hi,p_centered=p,available=np.nan,valid_draws=len(W)))
 result=pd.DataFrame(rows);mask=result.metric=='follower_minus_initiator';result.loc[mask,'p_holm24']=holm(result.loc[mask,'p_centered'].to_numpy());mask=result.metric=='spot_contribution_group_difference';result.loc[mask,'p_holm12']=holm(result.loc[mask,'p_centered'].to_numpy());_atomic_frame(result,'to_csv',T/f'inference_rms{half}_b{block}.csv', index=False)
 if block==7:_atomic_frame(pd.DataFrame(kmrows),'to_csv',T/f'km_rms{half}.csv', index=False);_atomic_frame(pd.DataFrame(summaries),'to_csv',T/f'survival_rms{half}.csv', index=False)
 print('INFERENCE COMPLETE',half,block,flush=True)

if __name__=='__main__':{'monthly':monthly,'aggregate':aggregate,'infer':infer}[sys.argv[1]]()
