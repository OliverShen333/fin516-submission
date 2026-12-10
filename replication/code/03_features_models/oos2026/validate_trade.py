"""Point-by-point reference grid; distinguish eleven test months from full year."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
from safety import ROOT,BASE,RESULT,parser,authorize,audit,months_between
from trading import THETA
from metrics import weights
import pandas as pd
import numpy as np

def run(args):
    global RESULT
    RESULT=args.result
    old=pd.read_csv(BASE/'results/2026-12-05_delay23/tables/summary.csv',dtype={'theta':str})
    old=old[(old.group_type=='year')&(old.group=='2025')&(old.selection=='delay')]
    allmonths=months_between('2025-01','2025-12');paths=[ROOT/'wf_v24_delay23/monthly'/f'{m}.parquet' for m in allmonths]
    audit(args.output,'gross_reference_full2025',args.sample,allmonths,paths)
    df=pd.concat([pd.read_parquet(p) for p in paths],ignore_index=True);checks=[]
    for h in [1,5]:
        d=df[df.h==h]
        days,di=np.unique(d.day.astype(str),return_inverse=True);w=weights(len(days),h,7,20262405)
        for L in [0,1,2]:
            g=d[f'g_L{L}'].to_numpy()
            for model in ['O23','T23']:
                x=d[f'x_{model}_L{L}'].to_numpy()
                for th in THETA:
                    z=np.isfinite(g)&(x>=(-np.inf if th=='all' else float(th)));v=g[z]
                    r=old[(old.h==h)&(old.L==L)&(old.base_model==model)&(old.theta==th)].iloc[0]
                    for name,actual,ref in [('n',len(v),r.n),('mean_g',np.mean(v) if len(v) else np.nan,r.mean_g),('median_g',np.median(v) if len(v) else np.nan,r.median_g),('positive_share',np.mean(v>0) if len(v) else np.nan,r.positive_share)]:
                        error=abs(actual-ref);passed=bool((np.isnan(actual) and np.isnan(ref)) or error<1e-9)
                        checks.append(dict(scope='reference_full_2025',h=h,L=L,model=model,theta=th,metric=name,actual=actual,reference=ref,max_abs_error=error,passed=passed))
                    sums=np.column_stack([np.bincount(di[z],minlength=len(days)),np.bincount(di[z],weights=v,minlength=len(days))]);bs=w@sums
                    with np.errstate(divide='ignore',invalid='ignore'): means=bs[:,1]/bs[:,0]
                    ci=np.nanquantile(means,[.025,.975])
                    for name,actual,ref in [('mean_ci_lo',ci[0],r.mean_ci_lo),('mean_ci_hi',ci[1],r.mean_ci_hi)]:
                        error=abs(actual-ref);passed=bool((np.isnan(actual) and np.isnan(ref)) or error<1e-9)
                        checks.append(dict(scope='reference_full_2025',h=h,L=L,model=model,theta=th,metric=name,actual=actual,reference=ref,max_abs_error=error,passed=passed))
    data=pd.DataFrame(checks);data.to_csv(RESULT/'tables/gross_full2025_reconciliation.csv',index=False)
    drill=pd.read_csv(RESULT/'tables/trading_drill.csv',dtype={'theta':str});drill=drill[(drill.scope=='pooled')&(drill.scenario=='gross')]
    checks=[];dd=df[df.month.isin(args.months)]
    for _,r in drill.iterrows():
        d=dd[dd.h==r.h];g=d[f'g_L{r.L}'].to_numpy();x=d[f'x_{r.model}_L{r.L}'].to_numpy();z=np.isfinite(g)&(x>=(-np.inf if r.theta=='all' else float(r.theta)));v=g[z]
        err=abs(r['mean']-v.mean()) if len(v) else 0
        checks.append(dict(h=r.h,L=r.L,model=r.model,theta=r.theta,n=int(z.sum()),max_abs_error=err,passed=bool(int(z.sum())==r.n and err<1e-9)))
    pd.DataFrame(checks).to_csv(RESULT/'tables/gross_drill_reconciliation.csv',index=False)
    assert data.passed.all() and all(r['passed'] for r in checks)
    print('GROSS',len(data),'full-year checks;',len(checks),'eleven-month checks; max',data.max_abs_error.max(),flush=True)

if __name__=='__main__':run(authorize(parser(__doc__).parse_args(),training=False))
