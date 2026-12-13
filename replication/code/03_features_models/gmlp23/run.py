"""GM23: sampled grid5 training, untouched validation rows, strict nested preprocessing."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
from common import *
os.environ.setdefault('GWF_OUT','signal_dataset_v1/wf_v25_gmlp23/import_guard')
from fit14 import GCOLS,ODD,stdparams,matrix
import general_template as ge
import mlp
from mlp import torch,train_one,predict_t,state_to_params
ROOT=Path(_fin_config.resolve('repo', ''))
RES=ROOT/'results/2026-12-05_gmlp23'
OUT=Path(_fin_config.resolve('data', 'derived/signal_dataset_v1/wf_v25_gmlp23'))
DATA=OUT.parents[1]/'general_dataset_v2_K5S'
MONTHS=[f'{y}-{m:02d}' for y in range(2020,2026) for m in range(1,13)]
GRID=[(h,d,w) for h in ([64,64],[128,128],[128,64,32],[256,128,64]) for d in (0.,.1) for w in (1e-5,1e-3)]
def js(p,v):
 p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('x') as f:json.dump(v,f,indent=2)
def sample(g):
 a=np.abs(g.z.to_numpy());c=g.clock.to_numpy();return (a>=2)|((a>=1)&(c%20==0))|(c%50==0)
def load(months,tag):
 assert set(months)<=set(MONTHS)
 cols=list(dict.fromkeys(ge.BASE+ge.lagcols(1)+ge.lagcols(5)))
 frames=[]
 for mo in months:frames.append(pd.read_parquet(DATA/f'{mo}.parquet',columns=cols))
 js(OUT/'inputs'/f'{tag}.json',dict(months=months,files=[str(DATA/f'{m}.parquet') for m in months]))
 return pd.concat(frames,ignore_index=True)
def features(g,scale):
 f=ge.features(g,scale=='norm',5);return {c:f[c] for c in GCOLS}
def target(g,h,scale,raw):
 y=g[[f'ys_h{h}',f'yp_h{h}']].to_numpy(float)
 if not raw:y*=np.column_stack([g.sign,-g.sign])
 if scale=='norm':y/=g.sigma.to_numpy(float)[:,None]
 assert np.isfinite(y).all();return y
def mirror(f):return {c:(-v if c in ODD else v) for c,v in f.items()}
def prep(f,y,raw):
 if raw:
  fm=mirror(f);f={c:np.concatenate([v,fm[c]]) for c,v in f.items()};y=np.concatenate([y,-y])
 p=stdparams(f,GCOLS);A,_=matrix(f,GCOLS,p);A=A[:,1:]
 lo,hi=np.quantile(y,[.01,.99],axis=0);yc=np.clip(y,lo,hi);mu=yc.mean(0);sd=yc.std(0);sd=np.where(sd>0,sd,1)
 return p,torch.tensor(A,dtype=torch.float32),torch.tensor((yc-mu)/sd,dtype=torch.float32),mu,sd
def transform(f,p):return torch.tensor(matrix(f,GCOLS,p)[0][:,1:],dtype=torch.float32)
def subset(f,m):return {c:v[m] for c,v in f.items()}
def select(scale):
 g=load(MONTHS[:12],'selection_'+scale);cut=g.loc[g.month.isin(MONTHS[:9]),'clock'].max()
 tr=g.month.isin(MONTHS[:9]).to_numpy()&g.grid5.to_numpy(bool)&(g.clock.to_numpy()<=cut-3600)&sample(g)
 va=g.month.isin(MONTHS[9:12]).to_numpy()&g.grid5.to_numpy(bool)&sample(g)
 f=features(g,scale);y=target(g,5,scale,False);p,X,Y,mu,sd=prep(subset(f,tr),y[tr],False);V=transform(subset(f,va),p);Z=torch.tensor((y[va]-mu)/sd,dtype=torch.float32)
 rows=[]
 for hidden,drop,wd in GRID:
  t=time.perf_counter();_,info=train_one(X,Y,V,Z,hidden,drop,wd,mlp.SEEDS[0]);rows.append(dict(hidden=hidden,dropout=drop,weight_decay=wd,**info,seconds=time.perf_counter()-t));print('SELECT',scale,rows[-1],flush=True)
 js(OUT/'selection'/f'{scale}.json',rows)
 best=min(rows,key=lambda r:r['best_val']);js(RES/f'architecture_{scale}.json',best)
def fit(k,tag='',only=None):
 t=time.perf_counter();months=MONTHS[k:k+12];mo=MONTHS[k+12];g=load(months+[mo],tag+mo)
 c=g.clock.to_numpy();end=g.loc[g.month.isin(months),'clock'].max();inner=g.loc[g.month.isin(months[:10]),'clock'].max()
 tr=g.month.isin(months).to_numpy()&g.grid5.to_numpy(bool)&(c<=end-3600)&sample(g)
 it=g.month.isin(months[:10]).to_numpy()&g.grid5.to_numpy(bool)&(c<=inner-3600)&sample(g)
 iv=g.month.isin(months[10:]).to_numpy()&g.grid5.to_numpy(bool)&sample(g);va=g.month.eq(mo).to_numpy()
 assert c[tr].max()+3600<c[va].min() and c[it].max()+3600<c[iv].min()
 assert not (tr&va).any() and not (it&iv).any() and not (iv&va).any()
 audit=dict(month=mo,train_months=months,inner_train_months=months[:10],inner_val_months=months[10:],purge=int(c[va].min()-c[tr].max()),inner_purge=int(c[iv].min()-c[it].max()),grid5=int(g.loc[va,'grid5'].sum()),event=int(g.loc[va,'event'].sum()),n_train=int(tr.sum()),n_inner=int(it.sum()),n_inner_val=int(iv.sum()))
 base=g.month.isin(months).to_numpy()&g.grid5.to_numpy(bool)&(c<=end-3600);az=abs(g.z.to_numpy())
 audit['sample_bins']=[dict(bin=label,total=int((base&(az>=lo)&(az<hi)).sum()),kept=int((tr&(az>=lo)&(az<hi)).sum())) for lo,hi,label in [(0,1,'[0,1)'),(1,2,'[1,2)'),(2,np.inf,'[2,inf)')]]
 out=g.loc[va,['clock','month','day','grid5','event','event_id','z','d','sigma','sign']].reset_index(drop=True);logs=[]
 for scale in ['bps','norm']:
  f=features(g,scale);a=json.loads((RES/f'architecture_{scale}.json').read_text())
  for model,h,raw in [('M1',5,False),('M1',1,False),('M2',5,True)]:
   if only and (model,h,scale)!=only:continue
   y=target(g,h,scale,raw);p,X,Y,mu,sd=prep(subset(f,tr),y[tr],raw);q,I,J,imu,isd=prep(subset(f,it),y[it],raw)
   V=transform(subset(f,iv),q);Z=torch.tensor((y[iv]-imu)/isd,dtype=torch.float32)
   if raw:V=torch.cat([V,transform(mirror(subset(f,iv)),q)]);Z=torch.cat([Z,torch.tensor((-y[iv]-imu)/isd,dtype=torch.float32)])
   B=transform(subset(f,va),p);BM=transform(mirror(subset(f,va)),p) if raw else None
   preds=[];save={};netlogs=[];tt=time.perf_counter()
   for si,seed in enumerate(mlp.SEEDS):
    mlp.MAX_EPOCHS=60;_,info=train_one(I,J,V,Z,a['hidden'],a['dropout'],a['weight_decay'],seed)
    extended=h==1 and scale=='bps' and info['epochs_run']>=60
    if extended:mlp.MAX_EPOCHS=120;_,info=train_one(I,J,V,Z,a['hidden'],a['dropout'],a['weight_decay'],seed)
    net,_=train_one(X,Y,None,None,a['hidden'],a['dropout'],a['weight_decay'],seed,fixed_epochs=max(1,info['best_epoch']))
    pp=predict_t(net,B).numpy().astype(float)*sd+mu
    if raw:pp=.5*(pp-(predict_t(net,BM).numpy().astype(float)*sd+mu))
    preds.append(pp);netlogs.append(dict(seed=seed,extended=extended,**info))
    print('SEED',mo,model,h,scale,seed,'best_epoch',info['best_epoch'],'elapsed',round(time.perf_counter()-tt,2),flush=True)
    for j,(W,b) in enumerate(state_to_params(net.state_dict())):save[f'W{j}_s{si}']=W;save[f'b{j}_s{si}']=b
   P=np.mean(preds,axis=0);legs=['rs','rp'] if raw else ['cs','cp']
   for j,leg in enumerate(legs):
    key=f'h{h}_{leg}_{scale}';out[key+'_y']=y[va,j].astype('float32');out[key+'_'+model]=P[:,j];out[key+'_'+model+'0']=float(mu[j])
   failed=not np.isfinite(P).all() or (P.std(0)<1e-8).any()
   logs.append(dict(model=model,h=h,scale=scale,seeds=netlogs,failed=bool(failed),seconds=time.perf_counter()-tt))
   dest=OUT/'weights'/f'{tag}{mo}_{model}_h{h}_{scale}.npz';dest.parent.mkdir(exist_ok=True,parents=True);assert not dest.exists()
   np.savez_compressed(dest,**save,mu=mu,sd=sd,B=B[:1024].numpy(),BM=BM[:1024].numpy() if raw else np.empty(0),pred=P[:1024],hidden=np.array(a['hidden']),prep=json.dumps(p),seeds=np.array(mlp.SEEDS))
   print('NET',mo,logs[-1],flush=True);del X,Y,I,J,V,Z,B,BM;gc.collect()
 dest=OUT/('preds' if not tag else tag)/f'{mo}.parquet';dest.parent.mkdir(exist_ok=True,parents=True);assert not dest.exists()
 temporary=dest.with_suffix('.parquet.tmp');out.to_parquet(temporary,index=False,compression='zstd');temporary.replace(dest)
 js(OUT/'checks'/f'{tag}{mo}.json',dict(audit=audit,networks=logs,wall=time.perf_counter()-t,rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
if __name__=='__main__':
 mode=sys.argv[1]
 if mode=='select':select(sys.argv[2])
 elif mode=='fit':fit(int(sys.argv[2]) if len(sys.argv)>2 else int(os.environ['SLURM_ARRAY_TASK_ID']))
 elif mode=='pilot':fit(0,sys.argv[2],('M1',5,'bps'))
 elif mode=='recover':fit(int(sys.argv[2]),'recovery_')
