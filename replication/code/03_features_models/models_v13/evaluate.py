# Resolve all research inputs and outputs through the public configuration.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
from common import *
METRICS=['ic','rank_ic','r2_centered','r2_train','quintile_spread','hit_rate']
def moments(y,x,l0):
 rx=rankdata(x);ry=rankdata(y);qs=pd.qcut(pd.Series(x),5,labels=False,duplicates='drop').to_numpy();finite=np.isfinite(qs);hi=(qs==np.nanmax(qs)) if finite.any() else np.zeros(len(x),bool);lo=(qs==np.nanmin(qs)) if finite.any() else np.zeros(len(x),bool)
 return [np.ones(len(y)),y,y*y,x,x*x,x*y,rx,ry,rx*rx,ry*ry,rx*ry,(y-x)**2,(y-l0)**2,y*hi,hi,y*lo,lo,((np.sign(x)==np.sign(y))&(y!=0)).astype(float),(y!=0).astype(float)]
def corr(n,x,y,xx,yy,xy):
 den=np.maximum(n*xx-x*x,0)*np.maximum(n*yy-y*y,0)
 return np.divide(n*xy-x*y,np.sqrt(den),out=np.full(np.shape(den),np.nan),where=den>0)
def metrics(s):
 n,y,yy,x,xx,xy,rx,ry,rxx,ryy,rxy,se,st,hy,hn,ly,ln,hit,hd=np.moveaxis(s,-1,0)
 with np.errstate(divide='ignore',invalid='ignore'):
  return np.stack([corr(n,x,y,xx,yy,xy),corr(n,rx,ry,rxx,ryy,rxy),1-se/(yy-y*y/n),1-se/st,hy/hn-ly/ln,hit/hd],axis=-1)
def role_arrays(df,role,scale,model=None,scheme='frozen'):
 spot=df.driver.to_numpy()=='spot_dominant';cs=spot if role=='leading' else ~spot
 suffix='_actual' if model is None else ('_L0' if model=='L0' else f'__{scheme}__{model}')
 return np.where(cs,df[f'Y_cs_{scale}'+suffix].to_numpy(),df[f'Y_cp_{scale}'+suffix].to_numpy()).astype(float)
def evaluate_cell(df,h,period,month,driver,role,scale,block):
 y=role_arrays(df,role,scale);l0=role_arrays(df,role,scale,'L0');base=role_arrays(df,role,scale,globals().get('EVALUATION_BASE','M0'));_,a0=daily(df,moments(y,base,l0));rows=[]
 models=globals().get('EVALUATION_MODELS',['M'+str(i) for i in range(8)]+(['H0','H1','H6','H7'] if h==5 else []))
 for scheme in globals().get('EVALUATION_SCHEMES',['frozen','rolling']):
  for model in models:
   x=role_arrays(df,role,scale,model,scheme);_,a=daily(df,moments(y,x,l0));point=metrics(a.sum(0));basepoint=metrics(a0.sum(0));packed=np.column_stack([a,a0]);bs=[];bd=[]
   for sample in bootstrap(packed,h,block):
    m=metrics(sample[:,:19]);b=metrics(sample[:,19:]);bs.append(m);bd.append(m-b)
   bs=np.concatenate(bs);bd=np.concatenate(bd);ci=np.nanquantile(bs,[.025,.975],axis=0);di=np.nanquantile(bd,[.025,.975],axis=0)
   row=dict(horizon=h,period=period,month=month,driver=driver,role=role,scale=scale,scheme=scheme,model=model,n=len(y),days=df.day.nunique(),block_days=block,reps=9999,seed=20261203+10*h,y_zero_n=int((y==0).sum()),x_zero_share=float((x==0).mean()))
   for i,m in enumerate(METRICS):row.update({m:float(point[i]),m+'_lo':float(ci[0,i]),m+'_hi':float(ci[1,i]),'delta_'+m:float(point[i]-basepoint[i]),'delta_'+m+'_lo':float(di[0,i]),'delta_'+m+'_hi':float(di[1,i])})
   rows.append(row)
 return rows
def readmonths(months,h):
 assert all('2021-01'<=m<='2025-12' for m in months)
 return pd.concat([pd.read_parquet(task_file(m,f'h{h}.parquet')) for m in months],ignore_index=True)
def main():
 mode=sys.argv[1];k=int(sys.argv[2]) if len(sys.argv)>2 else int(os.environ['SLURM_ARRAY_TASK_ID']);rows=[];t0=time.perf_counter()
 if mode=='month':
  tm=MONTHS[k]
  for h in [1,5]:
   df=readmonths([tm],h)
   for period,(a,b) in PERIODS.items():
    part=df[(df.day.astype(str)>=a)&(df.day.astype(str)<b)]
    if not len(part):continue
    for driver in ['spot_dominant','perp_dominant','combined']:
     dd=part[part.driver.isin(['spot_dominant','perp_dominant'])] if driver=='combined' else part[part.driver==driver]
     if not len(dd):continue
     for role in ['leading','following']:
      for scale in ['norm','bps']:rows+=evaluate_cell(dd,h,period,tm,driver,role,scale,3)
  name=f'month_{tm}'
 elif mode=='period':
  periods={**PERIODS,'ALL':('2021-01-01','2026-01-01')};h=[1,5][k//18];period=list(periods)[(k%18)//3];driver=['spot_dominant','perp_dominant','combined'][k%3];a,b=periods[period];months=[m for m in MONTHS if m>=a[:7] and m<=b[:7]];df=readmonths(months,h);df=df[(df.day.astype(str)>=a)&(df.day.astype(str)<b)];df=df[df.driver.isin(['spot_dominant','perp_dominant'])] if driver=='combined' else df[df.driver==driver]
  for role in ['leading','following']:
   for scale in ['norm','bps']:rows+=evaluate_cell(df,h,period,'ALL',driver,role,scale,7)
  name=f'period_{h}_{period}_{driver}'
 else:raise ValueError(mode)
 path=OUT/'eval'/f'{name}.csv';assert not path.exists();write_csv(pd.DataFrame(rows),path,index=False);print('EVAL',name,len(rows),'wall_s',time.perf_counter()-t0,flush=True)
if __name__=='__main__':main()
