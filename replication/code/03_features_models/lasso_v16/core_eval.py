# Resolve all research inputs and outputs through the public configuration.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
"""Delta metrics for core lists vs M0 / M6. task k: h=[1,5][k//6], period index k%6 (ALL,P0,P1,P2a,P2b,P2c); block 7d; 9999 reps; seed 20261204+10h."""
from common import *
from scipy.stats import rankdata
METRICS=['ic','rank_ic','r2_centered','r2_train']
def moments(y,x,l0):
 rx=rankdata(x);ry=rankdata(y)
 return [np.ones(len(y)),y,y*y,x,x*x,x*y,rx,ry,rx*rx,ry*ry,rx*ry,(y-x)**2,(y-l0)**2]
def corr(n,x,y,xx,yy,xy):
 den=np.maximum(n*xx-x*x,0)*np.maximum(n*yy-y*y,0)
 return np.divide(n*xy-x*y,np.sqrt(den),out=np.full(np.shape(den),np.nan),where=den>0)
def metrics(s):
 n,y,yy,x,xx,xy,rx,ry,rxx,ryy,rxy,se,st=np.moveaxis(s,-1,0)
 with np.errstate(divide='ignore',invalid='ignore'):return np.stack([corr(n,x,y,xx,yy,xy),corr(n,rx,ry,rxx,ryy,rxy),1-se/(yy-y*y/n),1-se/st],axis=-1)
def boot(a,h,block,reps=9999,chunk=64):
 rng=np.random.default_rng(20261204+10*h);n=len(a);b=min(block,n);nb=(n+b-1)//b
 for k in range(0,reps,chunk):
  starts=rng.integers(0,n-b+1,size=(min(chunk,reps-k),nb));idx=(starts[:,:,None]+np.arange(b)).reshape(len(starts),-1)[:,:n];yield a[idx].sum(1)
def readcore(h):
 return pd.concat([pd.read_parquet(OUT/'tasks'/f'core_{m}_h{h}.parquet') for m in MONTHS],ignore_index=True)
def main():
 k=int(sys.argv[1]) if len(sys.argv)>1 else int(os.environ['SLURM_ARRAY_TASK_ID']);h=[1,5][k//6];pn=['ALL']+list(PERIODS)[:5];period=pn[k%6];t0=time.perf_counter()
 per={**PERIODS,'ALL':('2021-01-01','2026-01-01')};a,b=per[period];df=readcore(h);assert df.month.max()<='2025-12'
 df=df[(df.day.astype(str)>=a)&(df.day.astype(str)<b)].reset_index(drop=True);rows=[]
 pairs=[('C_OLS','M0'),('C_OLS','M6'),('C_TREE','M0'),('C_TREE','M6'),('M6','M0'),('D_OLS','M0'),('D_TREE','M6'),('C_TREE','C_OLS')]
 for target in TARGETS:
  y=df[target+'_actual'].to_numpy();l0=df[target+'_L0'].to_numpy()
  pc={'M0':f'{target}__frozen__M0','M6':f'{target}__frozen__M6','C_OLS':f'{target}__core__C_OLS','C_TREE':f'{target}__core__C_TREE','D_OLS':f'{target}__core__D_OLS','D_TREE':f'{target}__core__D_TREE'}
  models=[m for m in pc if pc[m] in df.columns];days=None;arrs=[]
  for m in models:
   dd,a_=(lambda d,ar:(d,ar))(*(lambda days,ix:(days,np.column_stack([np.bincount(ix,weights=np.asarray(c,float),minlength=len(days)) for c in moments(y,df[pc[m]].to_numpy(),l0)])))(*np.unique(df.day.astype(str).to_numpy(),return_inverse=True)));arrs.append(a_)
  nm=len(models);packed=np.column_stack(arrs);pts={m:metrics(arrs[i].sum(0)) for i,m in enumerate(models)};bs=[]
  for s in boot(packed,h,7):bs.append(np.stack([metrics(s[:,13*i:13*(i+1)]) for i in range(nm)],axis=0))
  bs=np.concatenate(bs,axis=1)  # model x reps x metric
  for i,m in enumerate(models):
   ci=np.nanquantile(bs[i],[.025,.975],axis=0)
   rows.append(dict(h=h,period=period,target=target,model=m,pair='level',n=len(y),days=df.day.nunique(),**{mt:float(pts[m][j]) for j,mt in enumerate(METRICS)},**{mt+'_lo':float(ci[0,j]) for j,mt in enumerate(METRICS)},**{mt+'_hi':float(ci[1,j]) for j,mt in enumerate(METRICS)}))
  for p,q in pairs:
   if p in models and q in models:
    i,j=models.index(p),models.index(q);d=bs[i]-bs[j];ci=np.nanquantile(d,[.025,.975],axis=0)
    rows.append(dict(h=h,period=period,target=target,model=p,pair=f'{p}-{q}',n=len(y),days=df.day.nunique(),**{mt:float(pts[p][c]-pts[q][c]) for c,mt in enumerate(METRICS)},**{mt+'_lo':float(ci[0,c]) for c,mt in enumerate(METRICS)},**{mt+'_hi':float(ci[1,c]) for c,mt in enumerate(METRICS)}))
 path=OUT/'eval'/f'core_h{h}_{period}.csv';assert not path.exists();write_csv(pd.DataFrame(rows),path,index=False);print('EVAL',h,period,len(rows),time.perf_counter()-t0,flush=True)
if __name__=='__main__':main()
