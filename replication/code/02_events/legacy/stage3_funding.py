"""Funding conditions and event repair; all-sample explanatory analysis."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
_fin_sys.path.insert(0, str(_fin_package / "code/01_data"))
from stage_io import frame as _atomic_frame, text as _atomic_text
from stage3_event_features import *
import zipfile,hashlib
from raw_inputs import manifest as raw_manifest, raw_path
J=R/'derived/stage3_funding_v1';A=P/'funding';J.mkdir(parents=True,exist_ok=True);A.mkdir(parents=True,exist_ok=True)
FH=[1,2,5,10,30,60]
FCOLS=['event_id','start','day','day_id','month_id','month','year','driver','sign','D','z','dz','funding_valid','funding_bps','funding_slot','funding_age_s','to_settlement_s','after_settlement_s','near','time_group','rate_group','rate_bin']+PC[1:]
def prepare():
 manifest=raw_manifest(MONTHS[-1]);frames=[];audit=[]
 for r in manifest:
  if r['dataset']!='binance_funding' or r['date'] not in MONTHS:continue
  p=raw_path(r)
  with zipfile.ZipFile(p) as z:
   assert z.testzip() is None
   d=pd.read_csv(z.open(z.namelist()[0]))
  d['source_month']=r['date'];frames.append(d);audit.append(dict(month=r['date'],records=len(d),path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
 f=pd.concat(frames).sort_values('calc_time').reset_index(drop=True);assert f.calc_time.is_unique and np.isfinite(f.last_funding_rate).all();assert (f.funding_interval_hours==8).all();slot=f.calc_time.to_numpy()//28800000;assert np.array_equal(slot,np.arange(slot[0],slot[-1]+1));f['funding_bps']=1e4*f.last_funding_rate;_atomic_frame(f,'to_parquet',J/'funding.parquet', index=False);_atomic_frame(pd.DataFrame(audit),'to_csv',A/'funding_sources.csv', index=False)
 rows=[];qc=[]
 for half in [2,3]:
  e=pd.read_parquet(K/f'events_rms{half}.parquet');orig=pd.read_parquet(F/f'formation_rms{half}.parquet',columns=['event_id','start']);e=e.merge(orig,on='event_id',validate='one_to_one');t=e.start.to_numpy(float)*1000;ft=f.calc_time.to_numpy();ii=np.searchsorted(ft+60000,t,side='right')-1;nexti=np.searchsorted(ft,t,side='right');valid=(ii>=0);safe=np.maximum(ii,0);age=(t-ft[safe])/1000;valid&=(age<=28860);e['funding_valid']=valid;e['funding_bps']=np.where(valid,f.funding_bps.to_numpy()[safe],np.nan);e['funding_slot']=np.where(valid,safe,-1);e['funding_age_s']=np.where(valid,age,np.nan)
  # UTC eight-hour schedule is independently observed in all 6,576 source rows.
  nominal_next=(np.floor(t/28800000)+1)*28800000;e['to_settlement_s']=(nominal_next-t)/1000;e['after_settlement_s']=(t%28800000)/1000;e['near']=e.to_settlement_s<=1800;e['time_group']=np.select([e.to_settlement_s<=1800,e.to_settlement_s<=7200],['last30m','30to120m'],default='other');e['rate_group']=np.select([e.funding_bps<0,e.funding_bps==0,e.funding_bps>0],['negative','zero','positive'],default='unavailable');e['alignment']=np.sign(e.funding_bps*e.sign);e['D']=e.initial_deviation_bps;e['z']=e.D/e.sigma0;cuts=json.load(open(R/'derived/stage3_event_features_v1/feature_reference.json'))['bounds'];e['dz']=np.searchsorted(cuts['D'],e.D,side='right')*5+np.searchsorted(cuts['z'],e.z,side='right');e['month_id']=e.month.map({mo:i for i,mo in enumerate(MONTHS)});e['day_id']=e.day.map({d.strftime('%Y-%m-%d'):i for i,d in enumerate(DATES)});e['rate_bin']=np.select([e.funding_bps<0,e.funding_bps==0,e.funding_bps<=1.00000001,e.funding_bps>1.00000001],['negative','zero','positive_le1','positive_gt1'],default='unavailable');_atomic_frame(e,'to_parquet',J/f'events_rms{half}.parquet', index=False)
  for (year,group),g in e.groupby(['year','rate_group']):rows.append(dict(half=half,year=year,rate_group=group,events=len(g),rate_mean_bps=g.funding_bps.mean(),rate_median_bps=g.funding_bps.median(),rate_p10=g.funding_bps.quantile(.1),rate_p90=g.funding_bps.quantile(.9)))
  for lag in [0,60,300]:
   ind=np.searchsorted(ft+lag*1000,t,side='right')-1;good=ind>=0;changed=good&valid&(ind!=ii);qc.append(dict(half=half,guard_s=lag,valid=int(good.sum()),different_from60=int(changed.sum())))
  checks=0
  for k in np.random.default_rng(341+half).choice(len(e),min(1000,len(e)),replace=False):
   if valid[k]:assert ft[ii[k]]+60000<=t[k] and (ii[k]+1==len(ft) or ft[ii[k]+1]+60000>t[k]);checks+=1
  print('PREP',half,len(e),'funded',int(valid.sum()),'checks',checks,flush=True)
 _atomic_frame(pd.DataFrame(rows),'to_csv',A/'funding_coverage.csv', index=False);_atomic_frame(pd.DataFrame(qc),'to_csv',A/'availability_guards.csv', index=False)
 meta=dict(files=len(frames),records=len(f),interval_hours=[8],jitter_ms_max=int((ft%28800000).max()),missing_nominal_slots=0,guard_s=60,availability='source is settlement history; actual dissemination timestamps absent;60s guard proxy;0s/300s sensitivity',next_time='UTC nominal8h schedule validated against complete source;max47ms record jitter',first=str(pd.to_datetime(ft[0],unit='ms',utc=True)),last=str(pd.to_datetime(ft[-1],unit='ms',utc=True)),source_rate_bps=f.funding_bps.describe(percentiles=[.01,.1,.5,.9,.99]).to_dict());_atomic_text(A/'funding_audit.json',json.dumps(meta,indent=2));print(meta,flush=True)

def dataset(half,h,guard=60):
 e=pd.read_parquet(J/f'events_rms{half}.parquet',columns=FCOLS);e=e.sort_values('start').reset_index(drop=True)
 if guard!=60:
  f=pd.read_parquet(J/'funding.parquet');t=e.start.to_numpy()*1000;ft=f.calc_time.to_numpy();ix=np.searchsorted(ft+guard*1000,t,side='right')-1;safe=np.maximum(ix,0);good=(ix>=0)&((t-ft[safe])<=28800000+guard*1000);e['funding_valid']=good;e['funding_bps']=np.where(good,f.funding_bps.to_numpy()[safe],np.nan)
 r=pd.concat([pd.read_parquet(O/'outcomes'/mo/f'rms{half}_h{h}.parquet',columns=['event_id','available','spot_normalized','perp_normalized']) for mo in MONTHS],ignore_index=True);s=pd.concat([pd.read_parquet(O/'outcomes'/mo/f'survival_rms{half}.parquet') for mo in MONTHS],ignore_index=True);e=e.merge(r,on='event_id',validate='one_to_one').merge(s[['event_id','duration','hit','reason']],on='event_id',validate='one_to_one');e['endpoint_valid']=e.available;e=e[e.funding_valid&e.endpoint_valid].copy();e['S_norm']=e.spot_normalized;e['P_norm']=e.perp_normalized;e['total_norm']=e.S_norm+e.P_norm;e['difference_norm']=e.S_norm-e.P_norm;e['S_bps']=e.S_norm*e.D;e['P_bps']=e.P_norm*e.D;e['total_bps']=e.S_bps+e.P_bps;e['difference_bps']=e.S_bps-e.P_bps;e['hit_lower']=((e.hit==1)&(e.duration<=h)).astype(float);e['hit_upper']=e.hit_lower+((e.hit==0)&(e.reason=='price_gap')&(e.duration<h)).astype(float);assert (e.hit_upper<=1).all();return e

YN=['S_norm','P_norm','total_norm','difference_norm','S_bps','P_bps','total_bps','difference_bps','hit_lower','hit_upper']
def stdcompare(e,half,h,out):
 rows=[];draws={};checks=0
 for driver in FG:
  g=e.loc[e.driver==driver,['month_id','dz','sign','rate_bin','rate_group','time_group','day_id']+YN].copy()
  for label,col,levels,extra in [('rate_sign','rate_group',['negative','positive'],[]),('positive_size','rate_bin',['positive_le1','positive_gt1'],[]),('settlement','time_group',['other','30to120m','last30m'],['rate_bin'])]:
   f=g[g[col].isin(levels)].copy();strata=['month_id','dz','sign']+extra;cell,unique=pd.factorize(pd.MultiIndex.from_frame(f[strata]));f['cell']=cell;nc=len(unique);ng=len(levels);counts=np.stack([np.bincount(cell[f[col].eq(v)],minlength=nc) for v in levels]);keep=(counts>=30).all(0);ref=counts[:,keep].sum(0).astype(float);coverage=counts[:,keep].sum(1)/np.maximum(1,counts.sum(1));ref=ref/ref.sum() if ref.sum() else ref;lookup=np.full(nc,-1,int);lookup[keep]=np.arange(keep.sum());support=f[keep[cell]].copy();points=[];ifs=[]
   for k,level in enumerate(levels):
    z=support[support[col]==level];c=lookup[z.cell.to_numpy()];y=z[YN].to_numpy();n=counts[k,keep];sums=np.zeros((len(n),len(YN)));np.add.at(sums,c,y);means=np.divide(sums,n[:,None],out=np.zeros_like(sums),where=n[:,None]>0);point=ref@means if len(ref) else np.full(len(YN),np.nan);influence=np.zeros((ND,len(YN)))
    if len(ref):np.add.at(influence,z.day_id.to_numpy(int),(y-means[c])*(ref[c]/n[c])[:,None]);assert np.max(abs(influence.sum(0)))<1e-7;checks+=1
    points.append(point);ifs.append(influence)
    for j,m in enumerate(YN):rows.append(dict(half=half,horizon_s=h,driver=driver,comparison=label,level=level,metric=m,estimate=point[j],n_raw=int(counts[k].sum()),n_supported=int(n.sum()),support_pct=coverage[k]*100,cells=int(keep.sum()),type='mean'))
   if len(ref):
    for b in ([1,7,14] if half==2 else [7]):
     W=np.load(R/f'derived/stage1_leadlag_v1/summary/weights_b{b}.npy',mmap_mode='r');inf=np.column_stack(ifs);boot=np.empty((len(W),inf.shape[1]))
     for a in range(0,len(W),500):boot[a:a+500]=(np.asarray(W[a:a+500],float)-1)@inf
     for k,level in enumerate(levels):
      samples=points[k]+boot[:,k*len(YN):(k+1)*len(YN)];draws[f'{driver}_{label}_{level}_b{b}']=samples
      if b==7:
       for j in range(len(YN)):row=next(r for r in rows if r['driver']==driver and r['comparison']==label and r['level']==level and r['metric']==YN[j] and r['type']=='mean');row['lo'],row['hi']=np.quantile(samples[:,j],[.025,.975])
     for k in range(1,ng):
      point=points[k]-points[0];err=boot[:,k*len(YN):(k+1)*len(YN)]-boot[:,:len(YN)];samples=point+err
      for j,m in enumerate(YN):
       lo,hi=np.quantile(samples[:,j],[.025,.975]);pval=(1+np.sum(abs(err[:,j])>=abs(point[j])))/(len(W)+1);rows.append(dict(half=half,horizon_s=h,driver=driver,comparison=label,level=levels[k]+'_minus_'+levels[0],metric=m,estimate=point[j],lo=lo,hi=hi,p=pval,block=b,cells=int(keep.sum()),type='contrast'))
 _atomic_frame(pd.DataFrame(rows),'to_csv',out/'standardized.csv', index=False);np.savez_compressed(out/'standardized_draws.npz',**draws);return checks

def design(e):
 ref=json.load(open(R/'derived/stage3_event_features_v1/feature_reference.json'));raw=transform(e);bad=~np.isfinite(raw);cont=(np.where(bad,ref['median'],raw)-ref['mean'])/ref['sd'];spot=e.driver.eq('spot_dominant').to_numpy(float);bal=e.driver.eq('balanced').to_numpy(float);sg=e.sign.to_numpy();near=e.near.to_numpy(float);mid=e.time_group.eq('30to120m').to_numpy(float);rate=e.funding_bps.to_numpy();terms=['intercept']+[f'Dz{k}' for k in range(1,25)]+['driver_spot','driver_balanced','sign','spot_sign','balanced_sign']+CN+['vol_missing','fee_zero','fee_after','near','mid','near_sign','mid_sign'];cols=[np.ones(len(e))]+[(e.dz==k).to_numpy(float) for k in range(1,25)]+[spot,bal,sg,spot*sg,bal*sg]+list(cont.T)+[bad[:,0].astype(float),((e.start>=pd.Timestamp('2022-07-08T14:00Z').timestamp())&(e.start<pd.Timestamp('2023-03-22T00:00Z').timestamp())).to_numpy(float),(e.start>=pd.Timestamp('2023-03-22T00:00Z').timestamp()).to_numpy(float),near,mid,near*sg,mid*sg]
 for driver,dv in [('all',np.ones(len(e))),('spot',spot),('balanced',bal)]:
  for label,mult in [('plain',np.ones(len(e))),('sign',sg),('near',near),('near_sign',near*sg)]:terms.append(f'fund_{driver}_{label}');cols.append(rate*dv*mult)
 x=np.column_stack(cols);assert np.isfinite(x).all();return x,terms

def regression(e,half,h,out,guard):
 x,names=design(e);y=e[YN].to_numpy();days=e.day_id.to_numpy(int);mo=e.month_id.to_numpy(int);nc=len(names);cnt=np.bincount(mo,minlength=72);xm=np.zeros((72,nc));ym=np.zeros((72,len(YN)));np.add.at(xm,mo,x);np.add.at(ym,mo,y);xm=np.divide(xm,cnt[:,None],out=np.zeros_like(xm),where=cnt[:,None]>0);ym=np.divide(ym,cnt[:,None],out=np.zeros_like(ym),where=cnt[:,None]>0);xd=x-xm[mo];yd=y-ym[mo];active=np.sum(xd*xd,axis=0)>1e-10;active[0]=False;ix=np.flatnonzero(active);xx=xd[:,ix];scale=np.sqrt(np.sum(xx*xx,axis=0));xs=xx/scale;gram=xs.T@xs;bread=np.linalg.pinv(gram,rcond=1e-10);coef=bread@(xs.T@yd);res=yd-xs@coef
 # Independent event-level QR on the complete demeaned design.
 qr=np.linalg.lstsq(xs,yd,rcond=1e-10)[0];error=float(np.max(abs(qr-coef)));assert np.allclose(qr,coef,atol=1e-7,rtol=1e-6),(half,h,error);beta=coef/scale[:,None];names=[names[k] for k in ix];rows=[];profiles=[];score=np.zeros((ND,len(ix),len(YN)))
 for k in range(len(ix)):np.add.at(score[:,k,:],days,xs[:,k,None]*res)
 for lagmax in ([1,7,14] if half==2 else [7]):
  vcs=[]
  for j,m in enumerate(YN):
   s=score[:,:,j];meat=s.T@s
   for lag in range(1,lagmax+1):cross=s[lag:].T@s[:-lag];meat+=(1-lag/(lagmax+1))*(cross+cross.T)
   vc=bread@meat@bread/scale[:,None]/scale[None,:];vcs.append(vc);se=np.sqrt(np.maximum(np.diag(vc),0))
   for k,name in enumerate(names):rows.append(dict(half=half,horizon_s=h,guard_s=guard,hac_days=lagmax,metric=m,term=name,coef=beta[k,j],se=se[k],lo=beta[k,j]-1.96*se[k],hi=beta[k,j]+1.96*se[k],p=2*norm.sf(abs(beta[k,j]/se[k])) if se[k]>0 else np.nan,n=len(e)))
  # Per +1bp settled rate at fixed event source, deviation direction and timing.
  for driver in FG:
   for sign in [-1,1]:
    for near in [0,1]:
     v=np.zeros(len(names))
     for d in ['all']+(['spot'] if driver=='spot_dominant' else ['balanced'] if driver=='balanced' else []):
      for label,mult in [('plain',1),('sign',sign),('near',near),('near_sign',near*sign)]:v[names.index(f'fund_{d}_{label}')]=mult
     for j,m in enumerate(YN):val=v@beta[:,j];se=np.sqrt(max(0,v@vcs[j]@v));profiles.append(dict(half=half,horizon_s=h,guard_s=guard,hac_days=lagmax,driver=driver,sign=sign,near=near,metric=m,estimate=val,se=se,lo=val-1.96*se,hi=val+1.96*se,p=2*norm.sf(abs(val/se)) if se>0 else np.nan))
 _atomic_frame(pd.DataFrame(rows),'to_csv',out/'regression.csv', index=False);_atomic_frame(pd.DataFrame(profiles),'to_csv',out/'rate_slopes.csv', index=False);base=[k for k,name in enumerate(names) if not name.startswith('fund_')];bbase=np.linalg.lstsq(xs[:,base],yd,rcond=1e-10)[0];sse=(res**2).sum(0);sse0=((yd-xs[:,base]@bbase)**2).sum(0);assert np.all(sse<=sse0+1e-6);_atomic_frame(pd.DataFrame(dict(metric=YN,n=len(e),within_r2=1-sse/(yd*yd).sum(0),funding_increment_within_r2=(sse0-sse)/(yd*yd).sum(0))),'to_csv',out/'regression_fit.csv', index=False)
 return dict(qr_max_error=error,predictors=len(ix),rank=int(np.linalg.matrix_rank(gram,tol=1e-10)),condition=float(np.linalg.cond(gram)),n=len(e))

def tasklist():return [(a,h,60) for a in [2,3] for h in FH]+[(a,5,g) for a in [2,3] for g in [0,300]]
def estimate():
 half,h,guard=tasklist()[int(os.environ['SLURM_ARRAY_TASK_ID'])];out=J/f'rms{half}_h{h}_g{guard}';out.mkdir(parents=True,exist_ok=True);e=dataset(half,h,guard);print('LOADED',half,h,guard,len(e),flush=True);qc=regression(e,half,h,out,guard);print('REGRESSION',qc,flush=True)
 if guard==60:qc['standardization_checks']=stdcompare(e,half,h,out)
 coverage=e.groupby(['year','driver','rate_group','time_group']).size().rename('events').reset_index();_atomic_frame(coverage,'to_csv',out/'sample.csv', index=False);_atomic_text(out/'validation.json',json.dumps(qc,indent=2));print('DONE',half,h,guard,flush=True)


def speed():
 global YN
 half,h=[(a,h) for a in [2,3] for h in FH][int(os.environ['SLURM_ARRAY_TASK_ID'])];e=pd.read_parquet(J/f'events_rms{half}.parquet',columns=FCOLS);sv=pd.concat([pd.read_parquet(O/'outcomes'/mo/f'survival_rms{half}.parquet') for mo in MONTHS],ignore_index=True);e=e.merge(sv[['event_id','duration','hit','reason']],on='event_id',validate='one_to_one');e=e[e.funding_valid].copy();e['hit_lower']=((e.hit==1)&(e.duration<=h)).astype(float);e['hit_upper']=e.hit_lower+((e.hit==0)&(e.reason=='price_gap')&(e.duration<h)).astype(float);YN=['hit_lower','hit_upper'];out=J/f'speed_rms{half}_h{h}';out.mkdir(parents=True,exist_ok=True);checks=stdcompare(e,half,h,out)
 if h==5:
  rows=[]
  for (driver,rate,timing),z in e.groupby(['driver','rate_group','time_group']):
   n=len(z);risk=n;surv=1.;hist=z.groupby(['duration','hit']).size().unstack(fill_value=0);eventhist=np.bincount(z.duration.to_numpy(int),weights=z.hit,minlength=3601);endhist=np.bincount(z.duration.to_numpy(int),minlength=3601)
   for t in range(3601):
    if risk>0:surv*=1-eventhist[t]/risk
    risk-=endhist[t]
    if t in [0,1,2,5,10,30,60,120,300,600,1800,3600]:rows.append(dict(half=half,driver=driver,rate_group=rate,time_group=timing,seconds=t,km_repair=1-surv,risk_after=risk,n=n,lower=float(((z.hit==1)&(z.duration<=t)).mean()),upper=float((((z.hit==1)&(z.duration<=t))|((z.hit==0)&(z.reason=='price_gap')&(z.duration<t))).mean())))
  _atomic_frame(pd.DataFrame(rows),'to_csv',out/'km.csv', index=False)
  # Five-minute UTC clock bins distinguish recurring time-of-day patterns.
  e['clock_bin']=((e.start%28800)//300).astype(int);_atomic_frame(e.groupby(['driver','rate_group','clock_bin']).agg(events=('event_id','size'),hit5_lower=('hit_lower','mean'),hit5_upper=('hit_upper','mean')).reset_index(),'to_csv',out/'settlement_clock.csv', index=False)
 _atomic_text(out/'validation.json',json.dumps(dict(n=len(e),checks=checks,eligibility='all funded catalogue events;future endpoint availability independent')));print('SPEED',half,h,len(e),checks,flush=True)


def annual():
 half,year=[(a,y) for a in [2,3] for y in range(2020,2026)][int(os.environ['SLURM_ARRAY_TASK_ID'])];out=J/f'annual_rms{half}_{year}';out.mkdir(parents=True,exist_ok=True);e=dataset(half,5);e=e[e.year.astype(int)==year].copy();qc=regression(e,half,5,out,60);qc['standardization_checks']=stdcompare(e,half,5,out);_atomic_text(out/'validation.json',json.dumps(qc));print('ANNUAL',half,year,len(e),flush=True)
if __name__=='__main__':globals()[sys.argv[1]]()
