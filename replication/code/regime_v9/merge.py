# Resolve all research paths through the public package configuration.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / 'config.py').is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
_fin_sys.path.insert(0, str(_fin_package.parent))
import sys,json
from replication.code.regime_v9.common import *

NAMES=['period_metrics','period_differences','composition_adjusted','stratified_r2','dk_weighted_r2','group_importance_by_period','expanding_vs_rolling','monthly_series','recovery','leave_one_period_out']
def main():
    for name in NAMES:
        frames=[pd.read_csv(PARTS/f'{name}_h{h}.csv') for h in [1,5,60]]
        write(pd.concat(frames,ignore_index=True),name)
    diff=pd.read_csv(TABLES/'period_differences.csv');comp=pd.read_csv(TABLES/'composition_adjusted.csv');rec=pd.read_csv(TABLES/'recovery.csv');loo=pd.read_csv(TABLES/'leave_one_period_out.csv')
    rows=[]
    for _,r in diff.iterrows():
        if r.comparison not in ['P1-P0','P2-P0']:continue
        row=dict(horizon=r.horizon,target=r.target,layer=r.layer,metric=r.metric,comparison=r.comparison,change_verdict=r.verdict,difference=r.difference,ci_lo=r.ci_lo,ci_hi=r.ci_hi,relative_change=r.relative_change,attribution_verdict='not applicable',persistence_verdict='not applicable',transfer_verdict='not applicable')
        if r.metric=='r2':
            match=comp.loc[(comp.horizon==r.horizon)&(comp.target==r.target)&(comp.layer==r.layer)&(comp.comparison==r.comparison)]
            if len(match):row.update(attribution_verdict=match.verdict.iloc[0],adjusted_step=match.adjusted_step.iloc[0],adjusted_raw_ratio=match.ratio.iloc[0])
            match=loo.loc[(loo.horizon==r.horizon)&(loo.target==r.target)&(loo.layer==r.layer)&(loo.period=='P1')]
            if len(match):row.update(transfer_verdict=match.verdict.iloc[0],transfer_ratio=match.ratio.iloc[0],transfer_period='P1')
        match=rec.loc[(rec.horizon==r.horizon)&(rec.target==r.target)&(rec.layer==r.layer)&(rec.metric==r.metric)&(rec.period=='P2c')]
        if len(match):row['persistence_verdict']=match.verdict.iloc[0]
        rows.append(row)
    write(rows,'verdict')
    print('merged',len(rows),'verdict rows',flush=True)
if __name__=='__main__':main()
