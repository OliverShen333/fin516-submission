# Resolve all research inputs and outputs through the public configuration.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
"""Tabular MLP core (registered in results/2026-12-04_mlp/LOGIC.md). Import order: pandas/pyarrow before torch (GLIBCXX)."""
from common import *
import pyarrow
import torch,torch.nn as nn,torch.nn.functional as F
THREADS=int(os.environ.get('MLP_THREADS',4))
torch.set_num_threads(THREADS)
try:torch.set_num_interop_threads(1)
except RuntimeError:pass
torch.use_deterministic_algorithms(True)
SEEDS=[20261204+i for i in range(5)]
LR=1e-3;BATCH=4096;MAX_EPOCHS=60;PATIENCE=5
GRID=[(h,d,w) for h in ([64,64],[128,128],[128,64,32]) for d in (0.,.1) for w in (1e-5,1e-3)]
class Net(nn.Module):
 def __init__(s,din,hidden,drop):
  super().__init__();L=[];k=din
  for u in hidden:L+=[nn.Linear(k,u),nn.SiLU()]+([nn.Dropout(drop)] if drop>0 else []);k=u
  L.append(nn.Linear(k,2));s.f=nn.Sequential(*L)
 def forward(s,x):return s.f(x)
def lossf(kind):
 return (lambda p,y:F.mse_loss(p,y)) if kind=='mse' else (lambda p,y:F.huber_loss(p,y,delta=1.0))
@torch.no_grad()
def predict_t(net,X,bs=65536):
 net.eval();return torch.cat([net(X[i:i+bs]) for i in range(0,len(X),bs)])
def train_one(Xtr,Ytr,Xva,Yva,hidden,drop,wd,seed,kind='mse',fixed_epochs=None):
 """Xtr float32 tensor, Ytr standardized float32 (n,2). Early stop on Xva/Yva unless fixed_epochs."""
 torch.manual_seed(seed);net=Net(Xtr.shape[1],hidden,drop);opt=torch.optim.Adam(net.parameters(),lr=LR,weight_decay=wd);lf=lossf(kind)
 g=torch.Generator().manual_seed(seed);n=len(Xtr);best=np.inf;beste=0;stale=0;hist=[];E=fixed_epochs or MAX_EPOCHS
 for ep in range(1,E+1):
  net.train();perm=torch.randperm(n,generator=g)
  for i in range(0,n,BATCH):
   ix=perm[i:i+BATCH];opt.zero_grad();loss=lf(net(Xtr[ix]),Ytr[ix]);loss.backward();opt.step()
  if fixed_epochs is None:
   v=float(lf(predict_t(net,Xva),Yva));hist.append(v)
   if not np.isfinite(v):break
   if v<best:best=v;beste=ep;stale=0
   else:
    stale+=1
    if stale>=PATIENCE:break
 return net,dict(best_epoch=beste,best_val=best if fixed_epochs is None else None,epochs_run=len(hist) if fixed_epochs is None else fixed_epochs,val_hist=hist)
def cols_for(prep,Ztrain,frozen):
 fs=set(frozen);return [i for i in range(1,len(prep.names)) if prep.owners[i] in fs and Ztrain[:,i].std()>1e-12]
def std_targets(Y,mask_train):
 Yc=np.column_stack([clipy(Y[mask_train,j]) for j in range(2)]);sd=Yc.std(0);return Yc,Yc.mean(0),np.where(sd>0,sd,1.)
def np_forward(x,params):
 h=x.astype(np.float32)
 for i,(W,b) in enumerate(params):
  h=h@W.T+b
  if i<len(params)-1:h=h/(1+np.exp(-h))
 return h
def state_to_params(sd):
 ks=sorted({k.rsplit('.',1)[0] for k in sd},key=lambda s:int(s.split('.')[1]));return [(sd[k+'.weight'].numpy().copy(),sd[k+'.bias'].numpy().copy()) for k in ks]
