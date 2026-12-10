"""Subset attribution from sufficient statistics; no data reads in this module."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import numpy as np
from numba import njit

def centered(G,B,C):
 n=G[0,0];return G[1:,1:]-np.outer(G[1:,0],G[0,1:])/n,B[1:]-G[1:,0,None]*B[0]/n,C-B[0]**2/n

def fit(G,B):
 return np.linalg.pinv(G,rcond=1e-12)@B

def metrics(G,B,C,owners,features):
 H,b,t=centered(G,B,C);iv=np.linalg.pinv(H,rcond=1e-12);beta=iv@b;r2=np.sum(b*beta,axis=0)/t
 u=[];red=[]
 for f in features:
  jj=np.where(np.array(owners[1:])==f)[0];keep=np.where(np.array(owners[1:])!=f)[0]
  pred=np.linalg.pinv(H[np.ix_(keep,keep)],rcond=1e-12)@b[keep]
  u.append(r2-np.sum(b[keep]*pred,axis=0)/t)
  j=jj[0];kk=np.delete(np.arange(len(H)),j)
  red.append(H[j,kk]@np.linalg.pinv(H[np.ix_(kk,kk)],rcond=1e-12)@H[kk,j]/H[j,j] if H[j,j]>1e-14 else np.nan)
 return r2,np.array(u),np.array(red),beta

@njit(cache=True)
def sample(H,b,t,groups,perms):
 """Sweep residual covariance; simultaneous targets; group missing flags with owner."""
 nperm,p=perms.shape;q=b.shape[1];out=np.zeros((nperm,p,q));d=H.shape[0]
 for a in range(nperm):
  R=H.copy();z=b.copy()
  for k in range(p):
   j=perms[a,k]
   for col in range(d):
    if groups[col]!=j:continue
    v=R[:,col].copy();yz=z[col].copy();den=R[col,col]
    if den<=1e-10:continue
    for tt in range(q):out[a,j,tt]+=yz[tt]*yz[tt]/den/t[tt]
    for x in range(d):
     for y in range(d):R[x,y]-=v[x]*v[y]/den
     for tt in range(q):z[x,tt]-=v[x]*yz[tt]/den
 return out

@njit(cache=True)
def oos_sample(G,B,C,V,W,Z,groups,perms):
 """Inverse-border updates include intercept; evaluate raw validation SSE."""
 nperm,p=perms.shape;d=G.shape[0];q=B.shape[1];out=np.zeros((nperm,p,q))
 for a in range(nperm):
  inv=np.zeros((d,d));inv[0,0]=1/G[0,0];be=np.zeros((d,q));be[0]=B[0]/G[0,0]
  prev=Z-2*be[0]*W[0]+be[0]**2*V[0,0]
  for k in range(p):
   j=perms[a,k]
   for col in range(1,d):
    if groups[col-1]!=j:continue
    v=inv@G[:,col];den=G[col,col]-G[col]@v
    if den<=1e-8:continue
    delta=(B[col]-G[col]@be)/den
    for x in range(d):
     for tt in range(q):be[x,tt]-=v[x]*delta[tt]
    be[col]+=delta
    for x in range(d):
     for y in range(d):inv[x,y]+=v[x]*v[y]/den
     inv[x,col]=-v[x]/den;inv[col,x]=-v[x]/den
    inv[col,col]=1/den
   sse=Z.copy()
   for tt in range(q):
    for x in range(d):
     sse[tt]-=2*be[x,tt]*W[x,tt]
     for y in range(d):sse[tt]+=be[x,tt]*V[x,y]*be[y,tt]
   out[a,j]=prev-sse;prev=sse
 return out

def permutations(p,n,seed=20261204):
 rng=np.random.default_rng(seed);return np.array([rng.permutation(p) for _ in range(n)])

def bootstrap(Gs,Bs,Cs,owners,features,reps=9999,block=3):
 rng=np.random.default_rng(20261204+1100);n=len(Gs);block=min(block,n);nb=(n+block-1)//block;vals=[]
 for _ in range(reps):
  starts=rng.integers(0,n-block+1,size=nb);ix=(starts[:,None]+np.arange(block)).ravel()[:n]
  # Precision identity gives exact conditional deletion for ordinary single-column owners.
  G=Gs[ix].sum(0);B=Bs[ix].sum(0);C=Cs[ix].sum(0);H,b,t=centered(G,B,C);iv=np.linalg.pinv(H,rcond=1e-12);be=iv@b;u=[]
  for f in features:
   js=np.where(np.array(owners[1:])==f)[0]
   u.append(np.sum(be[js]*(np.linalg.pinv(iv[np.ix_(js,js)],rcond=1e-12)@be[js]),axis=0)/t)
  vals.append(u)
 return np.quantile(np.array(vals),[.025,.975],axis=0)
