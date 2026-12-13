# Resolve all research paths through the public package configuration.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / 'config.py').is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
_fin_sys.path.insert(0, str(_fin_package.parent))
"""Merge parallel parts; preregistered verdicts and descriptive breakpoint."""
from replication.code.monthly_v10.common import *

def main():
    names={'monthly':'monthly_leader_follower','full':'monthly_full_calendar','period':'period_leader_follower','c1':'consistency_c1','c2':'trend_c2','c4':'outlier_months_c4'};data={}
    for part,name in names.items():
        paths=sorted((PART/'stats').glob(f'*_{part}.csv'));assert len(paths)==72,(part,len(paths))
        data[part]=pd.concat([pd.read_csv(p) for p in paths],ignore_index=True)
        put(data[part],TABLE/f'{name}.csv')
    composition=pd.concat([pd.read_csv(PART/'months'/f'{m}_composition.csv') for m in MONTHS],ignore_index=True)
    put(composition,TABLE/'monthly_composition.csv')
    out=[]
    for h in [1,5]:
        df=data['full'];ss=df.loc[(df.horizon==h)&(df.driver=='combined')&(df.D_bin=='>=1')&(df.role=='follower')&(df.scale=='bps')].sort_values('month')
        nall=60;ss=ss.loc[(~ss.small_sample)&np.isfinite(ss.r2)];x=ss.r2.to_numpy();n=len(x);candidates=[]
        for k in range(6,n-5):
            rss=float(np.square(x[:k]-x[:k].mean()).sum()+np.square(x[k:]-x[k:].mean()).sum())
            candidates.append(dict(horizon=h,breakpoint_month=ss.month.iloc[k],left_months=k,right_months=n-k,rss=rss,left_mean=x[:k].mean(),right_mean=x[k:].mean(),months_excluded=nall-n,exploratory=True,post_hoc=True))
        scan=pd.DataFrame(candidates);best=int(scan.rss.idxmin());optimal=scan.loc[best,'breakpoint_month']
        for i,row in scan.iterrows():
            row=row.to_dict();row.update(best_breakpoint=optimal,is_best=i==best,is_neighbor=abs(i-best)==1,is_requested_candidate=row['breakpoint_month'] in ['2022-07','2023-04']);out.append(row)
    put(out,TABLE/'breakpoint_c3.csv')
    verdict=[]
    for rule in ['c1','c2']:
        for row in data[rule].to_dict('records'):
            if rule=='c1' and not row['formal_c1']:continue
            verdict.append(dict(rule=rule.upper(),**{k:row[k] for k in ['period']+KEY},verdict=row['verdict'],months_excluded=row['months_excluded'],value=row.get('coverage',row.get('slope_per_month')),ci_lo=row.get('ci_lo',np.nan),ci_hi=row.get('ci_hi',np.nan)))
    put(verdict,TABLE/'verdict.csv')
    print('merge complete', {k:len(v) for k,v in data.items()},flush=True)
if __name__=='__main__':main()
