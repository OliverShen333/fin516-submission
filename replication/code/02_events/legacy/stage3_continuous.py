"""Continuous deviation and formation characteristics, full-sample contributions."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
_fin_sys.path.insert(0, str(_fin_package / "code/01_data"))
from stage_io import frame as _atomic_frame, text as _atomic_text
import stage3_funding as fund
from stage3_funding import *
from scipy.linalg import qr
J=R/'derived/stage3_continuous_v1';A=P/'continuous';J.mkdir(parents=True,exist_ok=True);A.mkdir(parents=True,exist_ok=True);(J/'formation').mkdir(parents=True,exist_ok=True)
FORM=['event_id','start','anchor_clock','spot_push_bps','perp_push_bps','formation_seconds','formation_has_gap','spot_positive_share','center_push_bps','anchor_residual_bps']
MODEL=['L','Q','F','FQ','G25']
YM=['S_norm','P_norm','total_norm','difference_norm','S_bps','P_bps','total_bps','difference_bps']
def monthly():
 mo=MONTHS[int(os.environ['SLURM_ARRAY_TASK_ID'])];frames={a:pd.read_parquet(F/f'formation_rms{a}.parquet',columns=FORM,filters=[('month','==',mo)]) for a in [2,3]};earliest=min(int(e.anchor_clock.min()) for e in frames.values());first=pd.to_datetime(earliest,unit='s',utc=True).strftime('%Y-%m');checks=0
 for market in ['spot','perp']:
  chunks=[]
  for source in MONTHS[MONTHS.index(first):MONTHS.index(mo)+1]:chunks.append(pd.read_parquet(B/source/f'{market}.parquet',columns=['grid_us','quantity','buy_quantity'],filters=[('grid_us','>=',earliest*1000000-1)]))
  d=pd.concat(chunks,ignore_index=True);clock=(d.grid_us.to_numpy()+1)//1000000;q=d.quantity.to_numpy();buy=d.buy_quantity.to_numpy();pq=np.r_[0.,np.cumsum(q,dtype=np.longdouble)];pb=np.r_[0.,np.cumsum(buy,dtype=np.longdouble)];assert np.all(np.diff(clock)==1)
  for half,e in frames.items():
   lo=np.searchsorted(clock,e.anchor_clock,side='right');hi=np.searchsorted(clock,e.start,side='right');nq=np.asarray(pq[hi]-pq[lo],float);nb=np.asarray(pb[hi]-pb[lo],float);e[f'form_{market}_qty']=nq;e[f'form_{market}_imbalance']=np.divide(2*nb-nq,nq,out=np.full(len(e),np.nan),where=nq>0)
   for k in np.random.default_rng(802+half+MONTHS.index(mo)).choice(len(e),min(20,len(e)),replace=False):
    assert np.isclose(nq[k],q[lo[k]:hi[k]].sum(),rtol=1e-7,atol=1e-6);assert np.isclose(nb[k],buy[lo[k]:hi[k]].sum(),rtol=1e-7,atol=1e-6);checks+=2
 for half,e in frames.items():_atomic_frame(e.drop(columns=['start']),'to_parquet',J/'formation'/f'{mo}_rms{half}.parquet', index=False)
 _atomic_text(J/'formation'/f'{mo}_validation.json',json.dumps(dict(month=mo,checks=checks,earliest_anchor=earliest,interval='(anchor,start] clock endpoints;all underlying calendar seconds')));print('FORMATION',mo,checks,flush=True)
def prepare():
 e=pd.read_parquet(fund.J/'events_rms2.parquet',columns=['D','z']);ref=dict(D_median=float(e.D.median()),z_median=float(e.z.median()),D_p25=float(e.D.quantile(.25)),D_p75=float(e.D.quantile(.75)),z_p25=float(e.z.quantile(.25)),z_p75=float(e.z.quantile(.75)))
 for half in [2,3]:
  f=pd.concat([pd.read_parquet(J/'formation'/f'{mo}_rms{half}.parquet') for mo in MONTHS],ignore_index=True);assert f.event_id.is_unique;_atomic_frame(f,'to_parquet',J/f'formation_rms{half}.parquet', index=False)
  if half==2:
   ref['formation_duration_median']=float(f.formation_seconds.median());ref['formation_duration_p25']=float(f.formation_seconds.quantile(.25));ref['formation_duration_p75']=float(f.formation_seconds.quantile(.75));ref['formation_missing']={c:int(f[c].isna().sum()) for c in f};ref['formation_median']={c:float(f[c].median()) for c in ['spot_push_bps','perp_push_bps','formation_seconds','form_spot_imbalance','form_perp_imbalance']}
 _atomic_text(J/'reference.json',json.dumps(ref,indent=2));print('REFERENCE',ref,flush=True)
def data(half,h):
 e=fund.dataset(half,h);f=pd.read_parquet(J/f'formation_rms{half}.parquet');e=e.merge(f,on='event_id',validate='one_to_one');assert (e.formation_seconds>=1).all();e['form_spot_widen_pressure']=-e.sign*e.form_spot_imbalance;e['form_perp_widen_pressure']=e.sign*e.form_perp_imbalance;return e

def design(e,model):
 x0,n0=fund.design(e);ix=[i for i,n in enumerate(n0) if not n.startswith('Dz')];cols=list(x0[:,ix].T);names=[n0[k] for k in ix];ref=json.load(open(J/'reference.json'));d=e.D.to_numpy()-ref['D_median'];z=e.z.to_numpy()-ref['z_median'];spot=e.driver.eq('spot_dominant').to_numpy(float);bal=e.driver.eq('balanced').to_numpy(float)
 def add(n,v):names.append(n);cols.append(np.asarray(v,float))
 if model=='G25':
  for k in range(1,25):add(f'Dz{k}',e.dz.eq(k))
 else:
  for name,v in [('D',d),('z',z)]:
   add(name,v);add(name+'_spot',v*spot);add(name+'_balanced',v*bal)
  if model in ['Q','FQ']:
   for name,v in [('D2',d*d),('z2',z*z),('Dz',d*z)]:add(name,v)
  if model in ['F','FQ']:
   for name in ['spot_push_bps','perp_push_bps']:
    raw=e[name].to_numpy();add(name,np.where(np.isfinite(raw),raw,ref['formation_median'][name]))
   duration=np.log1p(e.formation_seconds.to_numpy())-np.log1p(ref['formation_duration_median']);add('log_duration',duration);add('log_duration_spot',duration*spot);add('log_duration_balanced',duration*bal)
   for name in ['form_spot_widen_pressure','form_perp_widen_pressure']:
    raw=e[name].to_numpy();add(name,np.where(np.isfinite(raw),raw,0.))
   add('formation_gap',e.formation_has_gap);missing=~np.isfinite(e[['spot_push_bps','perp_push_bps','formation_seconds','form_spot_widen_pressure','form_perp_widen_pressure']].to_numpy()).all(1)
   if missing.any():add('formation_missing',missing)
 x=np.column_stack(cols);assert np.isfinite(x).all();return x,names

def fit(e,half,h,model,out,year='all'):
 x,names0=design(e,model);y=e[YM].to_numpy();day=e.day_id.to_numpy(int);mo=e.month_id.to_numpy(int);n=len(e);cnt=np.bincount(mo,minlength=72);xm=np.zeros((72,len(names0)));ym=np.zeros((72,len(YM)));np.add.at(xm,mo,x);np.add.at(ym,mo,y);xm=np.divide(xm,cnt[:,None],out=np.zeros_like(xm),where=cnt[:,None]>0);ym=np.divide(ym,cnt[:,None],out=np.zeros_like(ym),where=cnt[:,None]>0);xd=x-xm[mo];yd=y-ym[mo];ss=np.sqrt((xd*xd).sum(0));active=ss>1e-8;active[0]=False;ix=np.flatnonzero(active);xx=xd[:,ix]/ss[ix];names=[names0[k] for k in ix]
 # Rank-revealing pivoted QR removes redundant nuisance indicators explicitly.
 gram=xx.T@xx;_,rr,piv=qr(gram,pivoting=True,mode='economic');rank=int(np.sum(abs(np.diag(rr))>abs(rr[0,0])*1e-10));sel=np.sort(piv[:rank]);dropped=[names[k] for k in range(len(names)) if k not in sel];xx=xx[:,sel];ix=ix[sel];names=[names[k] for k in sel];gram=xx.T@xx;bread=np.linalg.inv(gram);coef=bread@(xx.T@yd);res=yd-xx@coef;beta=coef/ss[ix,None];direct=np.linalg.lstsq(xx,yd,rcond=None)[0];error=float(np.max(abs(direct-coef)));assert np.allclose(direct,coef,rtol=1e-6,atol=1e-7),(half,h,model,year,error);scores=np.zeros((ND,len(names),len(YM)))
 for k in range(len(names)):np.add.at(scores[:,k,:],day,xx[:,k,None]*res)
 rows=[];effects=[];vcs={};ref=json.load(open(J/'reference.json'))
 for lagmax in ([1,7,14] if half==2 and year=='all' else [7]):
  for j,m in enumerate(YM):
   s=scores[:,:,j];meat=s.T@s
   for lag in range(1,lagmax+1):c=s[lag:].T@s[:-lag];meat+=(1-lag/(lagmax+1))*(c+c.T)
   vc=bread@meat@bread/ss[ix,None]/ss[ix][None,:];se=np.sqrt(np.maximum(np.diag(vc),0));vcs[(lagmax,m)]=vc
   for k,name in enumerate(names):rows.append(dict(half=half,horizon_s=h,model=model,year=year,hac_days=lagmax,metric=m,term=name,coef=beta[k,j],se=se[k],lo=beta[k,j]-1.96*se[k],hi=beta[k,j]+1.96*se[k],p=2*norm.sf(abs(beta[k,j]/se[k])) if se[k]>0 else np.nan,n=n))
  for driver in FG:
   for feature,step in [('D',1.),('z',1.),('spot_push_bps',1.),('perp_push_bps',1.),('log_duration',1.),('form_spot_widen_pressure',.1),('form_perp_widen_pressure',.1)]:
    if feature not in names:continue
    v=np.zeros(len(names));v[names.index(feature)]=step
    suffix='_spot' if driver=='spot_dominant' else '_balanced' if driver=='balanced' else ''
    if suffix and feature+suffix in names:v[names.index(feature+suffix)]=step
    for j,m in enumerate(YM):
     val=v@beta[:,j];se=np.sqrt(max(0,v@vcs[(lagmax,m)]@v));effects.append(dict(half=half,horizon_s=h,model=model,year=year,hac_days=lagmax,driver=driver,feature=feature,step=step,metric=m,estimate=val,se=se,lo=val-1.96*se,hi=val+1.96*se,p=2*norm.sf(abs(val/se)) if se>0 else np.nan,at_D=ref['D_median'],at_z=ref['z_median']))
 # Q/FQ derivatives and finite interquartile contrasts, all evaluated at fixed global reference.
 contrasts=[]
 for driver in FG:
  template=e.iloc[:1].copy();template['driver']=driver;template['D']=ref['D_median'];template['z']=ref['z_median'];template['formation_seconds']=ref['formation_duration_median']
  for feature,lo,hi in [('D',ref['D_p25'],ref['D_p75']),('z',ref['z_p25'],ref['z_p75']),('formation_seconds',ref['formation_duration_p25'],ref['formation_duration_p75'])]:
   if model=='G25' or (feature=='formation_seconds' and model not in ['F','FQ']):continue
   aa=template.copy();bb=template.copy();aa[feature]=lo;bb[feature]=hi;xa,na=design(aa,model);xb,nb=design(bb,model);assert na==names0 and nb==names0;v=(xb-xa)[0,ix]
   for j,m in enumerate(YM):
    val=v@beta[:,j];se=np.sqrt(max(0,v@vcs[(7,m)]@v));contrasts.append(dict(half=half,horizon_s=h,model=model,year=year,driver=driver,feature=feature,low=lo,high=hi,metric=m,estimate=val,se=se,lo=val-1.96*se,hi=val+1.96*se,p=2*norm.sf(abs(val/se)) if se>0 else np.nan))
 sse=(res*res).sum(0);tss=(yd*yd).sum(0);modelrows=[dict(half=half,horizon_s=h,model=model,year=year,metric=m,n=n,within_r2=1-sse[j]/tss[j],sse=sse[j],tss=tss[j],predictors=len(names),condition=float(np.linalg.cond(gram))) for j,m in enumerate(YM)]
 prefix=f'{model}';_atomic_frame(pd.DataFrame(rows),'to_csv',out/f'{prefix}_coefficients.csv', index=False);_atomic_frame(pd.DataFrame(effects),'to_csv',out/f'{prefix}_effects.csv', index=False);_atomic_frame(pd.DataFrame(contrasts),'to_csv',out/f'{prefix}_contrasts.csv', index=False);_atomic_frame(pd.DataFrame(modelrows),'to_csv',out/f'{prefix}_models.csv', index=False)
 return dict(model=model,n=n,qr_max_error=error,rank=rank,predictors=len(names),dropped=dropped,condition=float(np.linalg.cond(gram)))

def tasks():return [(a,h,'all') for a in [2,3] for h in FH]+[(a,5,str(y)) for a in [2,3] for y in range(2020,2026)]
def estimate():
 half,h,year=tasks()[int(os.environ['SLURM_ARRAY_TASK_ID'])];e=data(half,h)
 if year!='all':e=e[e.year.astype(str)==year].copy()
 out=J/f'rms{half}_h{h}_{year}';out.mkdir(parents=True,exist_ok=True);qc=[]
 for model in (MODEL if year=='all' else ['L','F']):
  qc.append(fit(e,half,h,model,out,year));print('FIT',half,h,year,model,len(e),flush=True)
 _atomic_text(out/'validation.json',json.dumps(qc,indent=2))
if __name__=='__main__':globals()[sys.argv[1]]()
