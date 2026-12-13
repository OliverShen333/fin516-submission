# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
_fin_sys.path.insert(0, str(_fin_package / "code/01_data"))
from stage_io import frame as _atomic_frame, text as _atomic_text
from pathlib import Path
import os,sys,json
import numpy as np,pandas as pd
from numba import njit
from ema_missing_revision import R,B,MONTHS,load
O=R/'derived/stage2_rms_full_v1';P=R/'eda/events/stage2_rms_full';O.mkdir(parents=True,exist_ok=True);P.mkdir(parents=True,exist_ok=True)
for folder in ['features','catalogues','outcomes','inference']:(O/folder).mkdir(parents=True,exist_ok=True)
HORIZONS=np.array([1,2,5,10,30,60,120,300,600,900,1800,3600],dtype=np.int64)
EPS=1e-10
@njit
def feature_engine(b,age):
 n=len(b);mu=np.full(n,np.nan);s2=np.full(n,np.nan);s3=np.full(n,np.nan);eligible2=np.zeros(n,np.bool_);eligible3=np.zeros(n,np.bool_);resets=np.zeros(n,np.bool_);status=np.zeros(n,np.uint8)
 W=120;bp=np.zeros(W);bg=np.zeros(W);rp=np.zeros(W);rg=np.zeros(W);lc=2.**(-.1);l2=2.**(-.5);l3=2.**(-1/3);tc=lc**W;t2=l2**W;t3=l3**W;sw=0.;sx=0.;w2=0.;v2=0.;w3=0.;v3=0.;nb=0;nr=0;first=-1
 for i in range(n):
  valid=np.isfinite(b[i])
  if age[i]>10 and first>=0:
   resets[i]=True;first=-1;bp[:]=0.;bg[:]=0.;rp[:]=0.;rg[:]=0.;sw=0.;sx=0.;w2=0.;v2=0.;w3=0.;v3=0.;nb=0;nr=0
  if sw>1e-12:mu[i]=sx/sw
  rr=np.nan
  if valid and np.isfinite(mu[i]):rr=b[i]-mu[i];rr=0. if abs(rr)<=EPS else rr
  if w2>1e-12:s2[i]=np.sqrt(max(0.,v2/w2))
  if w3>1e-12:s3[i]=np.sqrt(max(0.,v3/w3))
  base=valid and first>=0 and i-first>=60 and nb>=20 and nr>=20
  eligible2[i]=base and s2[i]>EPS;eligible3[i]=base and s3[i]>EPS
  if not valid:status[i]=0
  elif first<0 or i-first<60:status[i]=1
  elif nb<20:status[i]=2
  elif nr<20:status[i]=3
  elif not s2[i]>EPS:status[i]=4
  else:status[i]=5
  slot=i%W;oldb=bg[slot];oldr=rg[slot];newr=np.isfinite(rr);rr2=rr*rr if newr else 0.
  sx=lc*sx-tc*bp[slot]+(b[i] if valid else 0.);sw=lc*sw-tc*oldb+(1. if valid else 0.)
  v2=l2*v2-t2*rp[slot]+rr2;w2=l2*w2-t2*oldr+(1. if newr else 0.);v3=l3*v3-t3*rp[slot]+rr2;w3=l3*w3-t3*oldr+(1. if newr else 0.)
  nb=nb-int(oldb)+(1 if valid else 0);nr=nr-int(oldr)+(1 if newr else 0);bp[slot]=b[i] if valid else 0.;bg[slot]=1. if valid else 0.;rp[slot]=rr2;rg[slot]=1. if newr else 0.
  if nb==0:sw=0.;sx=0.
  if nr==0:w2=0.;v2=0.;w3=0.;v3=0.
  if valid and first<0:first=i
 return mu,s2,s3,eligible2,eligible3,resets,status

def features():
 mo=MONTHS[int(os.environ['SLURM_ARRAY_TASK_ID'])];clock,b,age,pad,n=load(mo);mu,s2,s3,e2,e3,reset,status=feature_engine(b,age);grid=clock[pad:]*1000000-1;prices=[]
 for market in ['spot','perp']:
  d=pd.read_parquet(B/mo/(market+'.parquet'),columns=['grid_us','vwap1']);assert np.array_equal(d.grid_us.to_numpy(),grid);prices.append(d.vwap1.to_numpy())
 residual=b-mu;residual=np.where(abs(residual)<=EPS,0.,residual);rng=np.random.default_rng(2026112800+MONTHS.index(mo));points=np.unique(np.r_[np.arange(pad,pad+5),rng.integers(pad+120,len(b),size=80),np.arange(len(b)-5,len(b))]);checks=0
 for i in points:
  a=max(0,i-120);recent=np.flatnonzero(reset[a:i+1]);a=a+int(recent[-1]) if len(recent) else a;j=np.arange(a,i);good=np.isfinite(b[j]);w=2.**(-(i-1-j[good])/10);ref=np.sum(w*b[j[good]])/w.sum() if len(w) else np.nan;assert np.isclose(ref,mu[i],equal_nan=True,atol=1e-8);checks+=1
  for half,arr in [(2,s2),(3,s3)]:
   good=np.isfinite(residual[j]);w=2.**(-(i-1-j[good])/half);ref=np.sqrt(np.sum(w*residual[j[good]]**2)/w.sum()) if len(w) else np.nan;assert np.isclose(ref,arr[i],equal_nan=True,atol=1e-8);checks+=1
 d=pd.DataFrame(dict(clock=clock[pad:],spot=prices[0],perp=prices[1],basis=b[pad:],mu=mu[pad:],sigma2=s2[pad:],sigma3=s3[pad:],eligible2=e2[pad:],eligible3=e3[pad:],reset=reset[pad:]));_atomic_frame(d,'to_parquet',O/'features'/(mo+'.parquet'), index=False)
 counts=np.bincount(status[pad:],minlength=6);out=dict(month=mo,calendar_n=n,raw_pair_available=int(np.isfinite(b[pad:]).sum()),eligible2=int(e2[pad:].sum()),eligible3=int(e3[pad:].sum()),resets=int(reset[pad:].sum()),abnormal2=int(np.sum(e2[pad:]&(abs(b[pad:]-mu[pad:])>=4*s2[pad:]))),abnormal3=int(np.sum(e3[pad:]&(abs(b[pad:]-mu[pad:])>=4*s3[pad:]))),status_counts=counts.tolist(),scalar_checks=checks)
 _atomic_text(O/'features'/(mo+'_validation.json'),json.dumps(out,indent=2));print('FEATURES',mo,out,flush=True)

@njit
def catalogue_step(clock,b,mu,sigma,eligible,reset,spot,perp,state):
 # state: active, armed, start, mu0, sigma0, basis0, sign, spot0, perp0, first_gap.
 rows=[(0.,0.,0.,0.,0.,0.,0.,0.,0.,0.,0.,0.,0.)];rows.pop();opened=0;active_points=0;active_valid_points=0
 for i in range(len(b)):
  t=clock[i]
  if reset[i]:
   if state[0]>0:
    rows.append((state[2],float(t),state[3],state[4],state[5],state[6],state[7],state[8],state[9],2.,0.,0.,float(i)))
   state[0]=0.;state[1]=0.
  if state[0]>0:
   if not np.isfinite(b[i]):
    if state[9]<0:state[9]=float(t)
   elif state[6]*(b[i]-state[3])<=2*state[4]:
    overshoot=1. if state[6]*(b[i]-state[3])<0 else 0.;opposite=1. if state[6]*(b[i]-state[3])< -2*state[4] else 0.
    rows.append((state[2],float(t),state[3],state[4],state[5],state[6],state[7],state[8],state[9],1.,overshoot,opposite,float(i)));state[0]=0.;state[1]=1.
  if eligible[i] and state[0]==0:
   z=(b[i]-mu[i])/sigma[i]
   if abs(z)<=2:state[1]=1.
   if state[1]>0 and abs(z)>=4:
    state[0]=1.;state[1]=0.;state[2]=float(t);state[3]=mu[i];state[4]=sigma[i];state[5]=b[i];state[6]=1. if z>0 else -1.;state[7]=spot[i];state[8]=perp[i];state[9]=-1.;opened+=1
  if state[0]>0:
   active_points+=1
   if np.isfinite(b[i]):active_valid_points+=1
 return rows,state,opened,active_points,active_valid_points
COLUMNS=['start','end','mu0','sigma0','basis0','sign','spot0','perp0','first_gap','end_code','overshoot_center','overshoot_opposite_band','close_month_row']
def write_closed(rows,half,closed_month):
 if not len(rows):return
 d=pd.DataFrame(rows,columns=COLUMNS);d['start']=d.start.astype(np.int64);d['end']=d.end.astype(np.int64);d['first_gap']=d.first_gap.astype(np.int64);d['sign']=d.sign.astype(np.int8);d['half']=half;d['event_id']=['rms'+str(half)+'_'+str(t) for t in d.start];d['month']=pd.to_datetime(d.start-1,unit='s',utc=True).dt.strftime('%Y-%m');d['day']=pd.to_datetime(d.start-1,unit='s',utc=True).dt.strftime('%Y-%m-%d');d['duration_observed']=d.end-d.start
 for mo,g in d.groupby('month'):
  out=O/'catalogues'/f'rms{half}'/mo;out.mkdir(parents=True,exist_ok=True);_atomic_frame(g,'to_parquet',out/(closed_month+'.parquet'), index=False)

def catalogue():
 from catalogue_summary import publish
 state={h:np.array([0.,0.,0.,0.,0.,0.,0.,0.,0.,-1.]) for h in [2,3]};stats=[];checks=0
 for mo in MONTHS:
  d=pd.read_parquet(O/'features'/(mo+'.parquet'));cl=d.clock.to_numpy();b=d.basis.to_numpy();mu=d.mu.to_numpy();reset=d.reset.to_numpy()
  for h in [2,3]:
   rows,state[h],opened,active,activevalid=catalogue_step(cl,b,mu,d['sigma'+str(h)].to_numpy(),d['eligible'+str(h)].to_numpy(),reset,d.spot.to_numpy(),d.perp.to_numpy(),state[h]);write_closed(rows,h,mo)
   stats.append(dict(month=mo,half=h,opened=opened,closed=len(rows),active_grid_points=active,active_valid_grid_points=activevalid,carried_active_end=bool(state[h][0]),carried_start=int(state[h][2]) if state[h][0] else -1));assert sum(int(r[9]==1.)+int(r[9]==2.) for r in rows)==len(rows);checks+=1
  print('CATALOGUE',mo,stats[-2:],flush=True)
 last=int(cl[-1])
 for h in [2,3]:
  st=state[h]
  if st[0]:write_closed([(st[2],float(last),st[3],st[4],st[5],st[6],st[7],st[8],st[9],3.,0.,0.,float(len(d)-1))],h,'end_of_dataset')
 _atomic_frame(pd.DataFrame(stats),'to_csv',O/'catalogue_monthly_state.csv', index=False);_atomic_text(O/'catalogue_validation.json',json.dumps(dict(months=len(MONTHS),checks=checks,continuous_across_months=True,last_clock=last),indent=2))
 publish(O,MONTHS,stats)

METRICS=['spot_normalized','perp_normalized','difference_normalized','total_normalized','absolute_distance_reduction','closer','terminal_inside','both_repair','spot_only','perp_only','both_widen','zero_component','directional_repair_at_endpoint']
def outcomes():
 mo=MONTHS[int(os.environ['SLURM_ARRAY_TASK_ID'])];j=MONTHS.index(mo);d=pd.read_parquet(O/'features'/(mo+'.parquet'));n=len(d)
 if j+1<len(MONTHS):nxt=pd.read_parquet(O/'features'/(MONTHS[j+1]+'.parquet'));d=pd.concat([d,nxt.iloc[:3600]],ignore_index=True)
 clock=d.clock.to_numpy();lpS=np.log(d.spot.to_numpy());lpP=np.log(d.perp.to_numpy());basis=d.basis.to_numpy();valid=np.isfinite(lpS)&np.isfinite(lpP);out=O/'outcomes'/mo;out.mkdir(parents=True,exist_ok=True);rows=[];daily=[];checks=0
 for half in [2,3]:
  files=list((O/'catalogues'/f'rms{half}'/mo).glob('*.parquet'))
  # A development catalogue keeps its administrative endpoint while the
  # extension records a real later closure for the carried event.
  if MONTHS[-1]<'2026':files=[f for f in files if f.stem=='end_of_dataset' or f.stem<=MONTHS[-1]]
  e=pd.concat([pd.read_parquet(f) for f in files],ignore_index=True).sort_values('start') if files else pd.DataFrame(columns=COLUMNS+['event_id','month','day','half'])
  _atomic_frame(e,'to_parquet',out/f'events_rms{half}.parquet', index=False)
  if not len(e):continue
  ix=np.searchsorted(clock,e.start.to_numpy());assert np.array_equal(clock[ix],e.start);assert np.allclose(basis[ix],e.basis0,atol=1e-8);assert np.allclose(d.mu.to_numpy()[ix],e.mu0,atol=1e-8);assert np.allclose(d['sigma'+str(half)].to_numpy()[ix],e.sigma0,atol=1e-8);assert np.all(d['eligible'+str(half)].to_numpy()[ix]);checks+=5
  sign=e.sign.to_numpy();den=abs(e.basis0.to_numpy()-e.mu0.to_numpy());assert np.all(den>=4*e.sigma0.to_numpy()-1e-8);checks+=1;day=e.day.to_numpy();endelapsed=e.end.to_numpy()-e.start.to_numpy();gap=e.first_gap.to_numpy();gapelapsed=gap-e.start.to_numpy();hit=(e.end_code.to_numpy()==1)&((gap<0)|(e.end.to_numpy()<gap))&(endelapsed<=3600);censorgap=np.where(gap>=0,gapelapsed-1,3600);administrative=np.minimum(3600,int(clock[-1])-e.start.to_numpy());duration=np.where(hit,endelapsed,np.minimum(censorgap,administrative));reason=np.where(hit,'repair',np.where((gap>=0)&(censorgap<=administrative)&(censorgap<3600),'price_gap','administrative'));surv=pd.DataFrame(dict(event_id=e.event_id,day=day,month=mo,half=half,duration=duration.astype(int),hit=hit,reason=reason));assert (surv.duration>=0).all();_atomic_frame(surv,'to_parquet',out/f'survival_rms{half}.parquet', index=False)
  for h in HORIZONS:
   dest=ix+h;inside=dest<len(clock);safe=np.minimum(dest,len(clock)-1);ok=inside&valid[safe];cs=sign*1e4*(lpS[safe]-np.log(e.spot0.to_numpy()))/den;cp=-sign*1e4*(lpP[safe]-np.log(e.perp0.to_numpy()))/den;distance=sign*(basis[safe]-e.mu0.to_numpy())/den;total=cs+cp;assert np.allclose((total*den)[ok],((1-distance)*den)[ok],atol=1e-7,rtol=1e-8);checks+=1
   values=dict(spot_normalized=cs,perp_normalized=cp,difference_normalized=cs-cp,total_normalized=total,absolute_distance_reduction=1-abs(basis[safe]-e.mu0.to_numpy())/den,closer=(abs(basis[safe]-e.mu0.to_numpy())<den).astype(float),terminal_inside=(abs(basis[safe]-e.mu0.to_numpy())<=2*e.sigma0.to_numpy()).astype(float),both_repair=((cs>0)&(cp>0)).astype(float),spot_only=((cs>0)&(cp<0)).astype(float),perp_only=((cs<0)&(cp>0)).astype(float),both_widen=((cs<0)&(cp<0)).astype(float),zero_component=((cs==0)|(cp==0)).astype(float),directional_repair_at_endpoint=(sign*(basis[safe]-e.mu0.to_numpy())<=2*e.sigma0.to_numpy()).astype(float))
   data=dict(event_id=e.event_id.to_numpy(),day=day,half=half,horizon_s=int(h),available=ok,continuous=inside&((gap<0)|(gapelapsed>h)),initial_abs_deviation=den,sign=sign)
   for name,val in values.items():data[name]=np.where(ok,val,np.nan)
   response=pd.DataFrame(data);_atomic_frame(response,'to_parquet',out/f'rms{half}_h{h}.parquet', index=False)
   for group,mask in [('all',np.ones(len(e),bool)),('positive',sign>0),('negative',sign<0)]:
    frame=pd.DataFrame(dict(day=day,available=ok.astype(int),catalogue=np.ones(len(e),int),**{m:np.where(ok,values[m],0.) for m in METRICS}));frame=frame[mask];g=frame.groupby('day').sum(numeric_only=True).reset_index();g['half']=half;g['horizon_s']=h;g['group']=group;daily.append(g)
   rows.append(dict(month=mo,half=half,horizon_s=int(h),events=len(e),available=int(ok.sum()),**{m:float(np.mean(values[m][ok])) if ok.any() else np.nan for m in METRICS},spot_median=float(np.median(cs[ok])) if ok.any() else np.nan,perp_median=float(np.median(cp[ok])) if ok.any() else np.nan,total_median=float(np.median(total[ok])) if ok.any() else np.nan,initial_abs_median=float(np.median(den)),strict_hit_by_h=int(np.sum(hit&(duration<=h)))))
  print('OUTCOMES',mo,half,len(e),flush=True)
 _atomic_frame(pd.DataFrame(rows),'to_csv',out/'summary.csv', index=False);_atomic_frame(pd.concat(daily,ignore_index=True),'to_parquet',out/'daily_sums.parquet', index=False) if daily else None;_atomic_text(out/'validation.json',json.dumps(dict(month=mo,checks=checks),indent=2))

if __name__=='__main__':{'features':features,'catalogue':catalogue,'outcomes':outcomes}[sys.argv[1]]()
