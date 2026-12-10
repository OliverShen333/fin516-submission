# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
from common import *
from aggregate import period_for
from fast_bootstrap import weighted_bootstrap
def main():
 k=int(sys.argv[1]) if len(sys.argv)>1 else int(os.environ['SLURM_ARRAY_TASK_ID']);period=(['ALL']+list(PERIODS))[k];months=[m for m in MONTHS if period=='ALL' or period_for(m)==period];rows=[]
 names=['intercept']+FULL+['miss_fund','miss_fund_x_sign'];idx=names.index('fund_x_sign')
 for scale in ['norm','bps']:
  for leg in ['cs','cp','diff','sum']:
   target=f'Y_{leg}_{scale}'
   for subset in ['ALL','near30','high_fund','intersection']:
    chunks=[]
    for m in months:
     path=OUT/'tasks'/f'{predtag(m)}_{target}_{subset}_fundcoef.npz'
     if not path.exists():continue
     with np.load(path) as z:
      ix=[names.index(n) for n in z['names']];g=np.zeros((len(z['days']),len(names),len(names)));b=np.zeros((len(z['days']),len(names)));g[:,np.array(ix)[:,None],np.array(ix)[None,:]]=z['G'];b[:,ix]=z['B'];chunks.append((z['days'].copy(),g,b))
    days=np.unique(np.concatenate([c[0] for c in chunks]));gs=np.zeros((len(days),len(names),len(names)));bs=np.zeros((len(days),len(names)))
    for dd,gg,bb in chunks:
     ix=np.searchsorted(days,dd);gs[ix]+=gg;bs[ix]+=bb
    beta=np.linalg.pinv(gs.sum(0),rcond=1e-12)@bs.sum(0);n=len(days);block=min(7,n);draw=[];dim=len(names);combined=np.column_stack([gs.reshape(n,-1),bs])
    for sums in weighted_bootstrap(combined,5,7):
     gg=sums[:,:dim*dim].reshape(-1,dim,dim);bb=sums[:,dim*dim:];betas=(np.linalg.pinv(gg,rcond=1e-12)@bb[:,:,None])[:,:,0];draw.extend(betas[:,idx])
    ci=np.quantile(draw,[.025,.975]);rows.append(dict(period=period,target=target,subset=subset,beta=beta[idx],beta_sign='positive' if beta[idx]>0 else 'negative' if beta[idx]<0 else 'zero',lo=ci[0],hi=ci[1],interval_status='positive' if ci[0]>0 else 'negative' if ci[1]<0 else 'includes zero',n_weighted=gs[:,0,0].sum(),days=n,windows=len(months),bootstrap=9999,block=7,basis='pooled rolling standardized training designs; repeated-window weights'))
    print('COEF',period,target,subset,flush=True)
 pd.DataFrame(rows).to_csv(OUT/'tasks'/f'fundcoef_{period}.csv',index=False)
if __name__=='__main__':main()
