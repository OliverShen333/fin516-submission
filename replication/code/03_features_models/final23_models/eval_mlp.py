"""Evaluate MLP vs M0/M1/M6/M7. usage: eval_mlp.py <month|period|dbin|legs> [k]. New files only. Bootstrap seed 20261204+10*h+300, 9999 reps, daily blocks (month 3, period 7)."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
from common import *
from evaluate import moments,metrics,METRICS,role_arrays
ALLP={**PERIODS,'ALL':('2021-01-01','2026-01-01')};DBINS=[('lt0.5',0,.5),('0.5-1',.5,1),('1-2',1,2),('ge2',2,1e9)]
def seed(h):return 20261204+10*h+300
def boot(a,h,block):
 rng=np.random.default_rng(seed(h));n=len(a);b=min(block,n);nb=(n+b-1)//b
 for k in range(0,9999,128):
  starts=rng.integers(0,n-b+1,size=(min(128,9999-k),nb));idx=(starts[:,:,None]+np.arange(b)).reshape(len(starts),-1)[:,:n]
  yield a[idx].sum(1)
def models(h):return ['M0','M6','MLP','O23','T23','T23old','T23legacy','N23']
def readm(months,h):
 parts=[]
 for m in months:
  old=pd.read_parquet(task_file(m,f'h{h}.parquet'));d=pd.read_parquet(OUT/'tasks'/f'{m}_h{h}_trees.parquet')
  assert old.event_id.to_list()==d.event_id.to_list()
  for c in old:
   if c.endswith('__frozen__M0') or c.endswith('__frozen__M6'):d[c]=old[c].to_numpy()
  for root,name in [(ROOT/'wf_v17_mlp','MLP'),(OUT,'N23')]:
   x=pd.read_parquet(root/'tasks'/f'{m}_h{h}_mlp.parquet');assert x.event_id.to_list()==d.event_id.to_list()
   for c in x:
    if c.endswith('__mlp'):d[c.replace('__mlp','__frozen__'+name)]=x[c].to_numpy()
  parts.append(d)
 return pd.concat(parts,ignore_index=True)
def cell(df,y,l0,arrs,h,block,meta):
 n=len(y);names=list(arrs);A=[daily(df,moments(y,arrs[k],l0))[1] for k in names];small=n<1000;pts=[metrics(a.sum(0)) for a in A];sse=[a.sum(0)[11] for a in A];rows=[]
 if not small:
  packed=np.column_stack(A);bs=np.concatenate([np.stack([metrics(s[:,19*i:19*(i+1)]) for i in range(len(names))],axis=1) for s in boot(packed,h,block)],axis=0)
 b0=names.index('M0');b6=names.index('M6')
 for i,k in enumerate(names):
  r=dict(**meta,horizon=h,n=n,block_days=block,small_sample=small,model=k,sse=float(sse[i]),reps=9999,seed=seed(h))
  for j,m in enumerate(METRICS):
   r[m]=float(pts[i][j]);r['delta_'+m]=float(pts[i][j]-pts[b0][j]);r['vsM6_'+m]=float(pts[i][j]-pts[b6][j])
   if not small:
    r[m+'_lo'],r[m+'_hi']=map(float,np.nanquantile(bs[:,i,j],[.025,.975]))
    r['delta_'+m+'_lo'],r['delta_'+m+'_hi']=map(float,np.nanquantile(bs[:,i,j]-bs[:,b0,j],[.025,.975]))
    r['vsM6_'+m+'_lo'],r['vsM6_'+m+'_hi']=map(float,np.nanquantile(bs[:,i,j]-bs[:,b6,j],[.025,.975]))
   for baseline in ['MLP','T23old','T23legacy','T23']:
    bi=names.index(baseline);r['vs'+baseline+'_'+m]=float(pts[i][j]-pts[bi][j])
    if not small:r['vs'+baseline+'_'+m+'_lo'],r['vs'+baseline+'_'+m+'_hi']=map(float,np.nanquantile(bs[:,i,j]-bs[:,bi,j],[.025,.975]))
  rows.append(r)
 return rows
def role_all(df,role,scale,ms):return {m:role_arrays(df,role,scale,m,'frozen') for m in ms}
def sel(df,driver):return df[df.driver.isin(['spot_dominant','perp_dominant'])] if driver=='combined' else df[df.driver==driver]
def main():
 kind=sys.argv[1];k=int(sys.argv[2]) if len(sys.argv)>2 else int(os.environ['SLURM_ARRAY_TASK_ID']);rows=[];t0=time.perf_counter()
 if kind=='month':
  tm=MONTHS[k]
  for h in [1,5]:
   df=readm([tm],h)
   for period,(a,b) in PERIODS.items():
    part=df[(df.day.astype(str)>=a)&(df.day.astype(str)<b)]
    if not len(part):continue
    for driver in ['spot_dominant','perp_dominant','combined']:
     dd=sel(part,driver)
     if not len(dd):continue
     for role in ['leading','following']:
      for scale in ['norm','bps']:rows+=cell(dd,role_arrays(dd,role,scale),role_arrays(dd,role,scale,'L0'),role_all(dd,role,scale,models(h)),h,3,dict(period=period,month=tm,driver=driver,role=role,scale=scale))
  name=f'month_{tm}'
 else:
  if kind=='period':h=[1,5][k//18];period=list(ALLP)[(k%18)//3];driver=['spot_dominant','perp_dominant','combined'][k%3]
  else:h=[1,5][k//6];period=list(ALLP)[k%6];driver='combined'
  a,b=ALLP[period];months=[m for m in MONTHS if a[:7]<=m<=b[:7]];df=readm(months,h);df=df[(df.day.astype(str)>=a)&(df.day.astype(str)<b)];df=sel(df,driver)
  if kind=='period':
   for role in ['leading','following']:
    for scale in ['norm','bps']:rows+=cell(df,role_arrays(df,role,scale),role_arrays(df,role,scale,'L0'),role_all(df,role,scale,models(h)),h,7,dict(period=period,month='ALL',driver=driver,role=role,scale=scale))
   name=f'period_{h}_{period}_{driver}'
  elif kind=='legs':
   for leg,pre in [('spot_leg','Y_cs'),('perp_leg','Y_cp')]:
    for scale in ['norm','bps']:
     rows+=cell(df,df[f'{pre}_{scale}_actual'].to_numpy(float),df[f'{pre}_{scale}_L0'].to_numpy(float),{m:df[f'{pre}_{scale}__frozen__{m}'].to_numpy(float) for m in models(h)},h,7,dict(period=period,month='ALL',driver=driver,role=leg,scale=scale))
   name=f'legs_{h}_{period}'
  elif kind=='dbin':
   for role in ['leading','following']:
    for scale in ['norm','bps']:
     for bn,lo,hi in DBINS:
      s=df[(df.D>=lo)&(df.D<hi)]
      if not len(s):continue
      rr=cell(s,role_arrays(s,role,scale),role_arrays(s,role,scale,'L0'),role_all(s,role,scale,models(h)),h,7,dict(period=period,month='ALL',driver=driver,role=role,scale=scale,dbin=bn,event_share=len(s)/len(df),d_lo=lo,d_hi=hi if hi<1e8 else np.inf));rows+=rr
   name=f'dbin_{h}_{period}'
  else:raise ValueError(kind)
 path=OUT/'eval'/f'{name}.csv';assert not path.exists();write_csv(pd.DataFrame(rows),path,index=False);print('EVAL',name,len(rows),'wall_s',round(time.perf_counter()-t0,1),flush=True)
if __name__=='__main__':main()
