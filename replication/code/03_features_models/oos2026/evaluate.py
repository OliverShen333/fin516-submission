"""Monthly signals and exact legacy point-estimate reconciliation."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
from safety import BASE,ROOT,RESULT,parser,authorize,audit
import numpy as np
import pandas as pd
from metrics import series,estimate,role_arrays

def run(args):
    global RESULT
    RESULT=args.result
    rows=[];paired=[];checks=[];delayrows=[]
    old=pd.read_csv(BASE/'results/2026-12-05_final23_models/tables/monthly_metrics.csv') if args.sample=='pseudo2025' else None
    olddelay=pd.read_csv(BASE/'results/2026-12-05_delay23_monthly/tables/monthly_ic.csv') if args.sample=='pseudo2025' else None
    for month in args.months:
        for protocol in args.protocols.split(','):
            for h in [1,5]:
                p=args.output/protocol/'signal'/f'{month}_h{h}.parquet';audit(args.output,f'eval_{protocol}_{month}_h{h}',args.sample,[month],[p])
                df=pd.read_parquet(p);rr,pp=series(df,h,protocol,month);rows+=rr;paired+=pp
                if protocol=='A' and args.sample=='pseudo2025':
                    for r in rr:
                        ref=old[(old.month==month)&(old.horizon==h)&(old.driver==r['driver'])&(old.role==r['role'])&(old.scale==r['scale'])&(old.model==r['model'])]
                        if len(ref)!=1:continue
                        for metric in ['ic','rank_ic','r2_centered','r2_train','quintile_spread','hit_rate']:
                            error=abs(r[metric]-ref.iloc[0][metric]);checks.append(dict(check='legacy_metric',month=month,h=h,model=r['model'],driver=r['driver'],role=r['role'],scale=r['scale'],metric=metric,max_abs_error=error,passed=error<1e-9))
        p=args.output/'A/monthly'/f'{month}.parquet'; cache=ROOT/'wf_v24_delay23/cache'/f'{month}.parquet' if args.sample=='pseudo2025' else args.output/'prepared/cache'/f'{month}.parquet'
        audit(args.output,'eval_delay_'+month,args.sample,[month],[p,cache])
        d=pd.read_parquet(p); c=pd.read_parquet(cache)
        for h in [1,5]:
            a=d[d.h==h].merge(c[['event_id']+[f'y_1_{h}_{leg}' for leg in ['cs','cp']]],on='event_id',validate='one_to_one')
            ok=np.isfinite(a.g_L1);a=a[ok]
            for model in ['O23','T23']:
                for target in ['simple_sum','log_sum','log_cs','log_cp']:
                    x=a[f'x_{model}_L1'].to_numpy() if target.endswith('sum') else a[f'p_1_{target[-2:]}_{model}'].to_numpy()
                    y=a.g_L1.to_numpy() if target=='simple_sum' else (sum(a[f'y_1_{h}_{leg}'].to_numpy() for leg in ['cs','cp']) if target=='log_sum' else a[f'y_1_{h}_{target[-2:]}'].to_numpy())
                    r,_=estimate(a,y,x,np.zeros(len(a)),h)
                    delayrows.append(dict(month=month,h=h,model=model,target=target,**r))
                    if args.sample=='pseudo2025':
                        ref=olddelay[(olddelay.month==month)&(olddelay.h==h)&(olddelay.model==model)&(olddelay.target==target)]
                        if len(ref)==1:
                            for metric in (['ic','slope','rank_ic'] if target=='simple_sum' else ['ic','slope']):
                                error=abs(r[metric]-ref.iloc[0][metric]);checks.append(dict(check='legacy_delay',month=month,h=h,model=model,metric=metric,target=target,max_abs_error=error,passed=error<1e-9))
    tag=args.months[0]+'_'+args.months[-1]
    for data,name in [(rows,'monthly_metrics'),(paired,'paired_metrics'),(checks,'metric_reconciliation'),(delayrows,'delay_metrics')]:pd.DataFrame(data).to_csv(RESULT/'tables'/f'{name}_{tag}.csv',index=False)
    print('METRICS',len(rows),'reconciliation',len(checks),'failed',sum(not r['passed'] for r in checks),flush=True)
    assert all(r['passed'] for r in checks)

if __name__=='__main__':
    p=parser(__doc__);p.add_argument('--protocols',default='A,B')
    run(authorize(p.parse_args()))
