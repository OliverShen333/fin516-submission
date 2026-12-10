"""Independent checks of the custom paired bootstrap and residualization."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
from run import *
assert os.environ.get('SLURM_JOB_ID')
rng=np.random.default_rng(841)
date=pd.date_range('2021-01-01','2021-03-31',freq='D').astype(str)
d=pd.DataFrame({'day':np.repeat(date,10)})
d['month']=d.day.str[:7];d['D']=rng.lognormal(size=len(d))
x=rng.normal(size=len(d))+d.D.to_numpy();y=.4*x+rng.normal(size=len(d))
points,draws,monthly=summarize(d,x,y)
sys.path.insert(0,str(BASE/'code/referee_pkg1'));import common_ref as c
days,ix=np.unique(d.day,return_inverse=True);a=daily(ix,len(days),x,y)
reference=np.concatenate([corr(z) for z in c.boot(a,SEED)])
checks=[dict(check='A_bootstrap_all_9999_draws',max_abs_diff=float(np.max(abs(reference-draws[:,0]))))]
nd=len(days);block=7;nb=(nd+block-1)//block;st=np.random.default_rng(SEED).integers(0,nd-block+1,(128,nb))
xx=x-d.groupby('month').D.transform('size').to_numpy()*0  # retain explicit event arrays
xc=x-pd.Series(x).groupby(d.month).transform('mean').to_numpy();yc=y-pd.Series(y).groupby(d.month).transform('mean').to_numpy()
brute=[]
for starts in st:
    sampled=(starts[:,None]+np.arange(block)).ravel()[:nd]
    events=np.concatenate([np.flatnonzero(ix==j) for j in sampled]);z=d.iloc[events]
    mics=[]
    for m in sorted(d.month.unique()):
        at=np.flatnonzero(z.month.eq(m));mics.append(np.corrcoef(x[events[at]],y[events[at]])[0,1])
    brute.append([np.corrcoef(x[events],y[events])[0,1],np.corrcoef(xc[events],yc[events])[0,1],np.nanmean(mics)])
err=np.max(abs(np.array(brute)-draws[:128]),axis=0)
checks.extend(dict(check='brute_event_resample_'+name,max_abs_diff=float(v)) for name,v in zip(['pooled','within_month','monthly_mean'],err))
xr,yr,co=residual(d,x,y)
for m,idx in d.groupby('month').indices.items():
    checks.append(dict(check='residual_orthogonality_'+m,max_abs_diff=float(max(abs(xr[idx].mean()),abs(yr[idx].mean()),abs(np.mean(xr[idx]*d.D.to_numpy()[idx])),abs(np.mean(yr[idx]*d.D.to_numpy()[idx]))))))
for row in checks:row['passed']=row['max_abs_diff']<1e-10
save(pd.DataFrame(checks),'checks/statistical_selfcheck.csv')
assert all(q['passed'] for q in checks),checks
print(checks,flush=True)
