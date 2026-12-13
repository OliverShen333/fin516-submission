# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
"""Render the registered descriptive comparison from completed tables only."""
import json
import os
import shutil
import sys
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd

from safety import BASE, ROOT, validate, months_between

R = BASE/'results/2026-12-06_oos2026_desc'
T = R/'tables/oos2026'
REF = R/'reference_v2'
REPORT = R/'report'
SAMPLES = ['P2c','P3','2026']
GROUPS = ['all','perp_dominant','spot_dominant']
LABELS = {'all':'All','perp_dominant':'Perp-led','spot_dominant':'Spot-led','balanced':'Balanced'}


def write(d,p):
    assert not p.exists(),p
    d.to_csv(p,index=False)


def compare_tables():
    data={}
    for name,oldname in [('lead','A_period_r2'),('ic_levels','A_period_ic_levels'),('ic_directions','A_period_ic_directions')]:
        d=pd.read_csv(T/(name+'.csv')); d['period']=np.where(d['sample']=='overall','2026',d['sample'])
        old=pd.read_csv(REF/(oldname+'.csv'));old['sample']=old.period
        monthly=pd.read_csv(REF/(name+'_monthly.csv'));monthly['period']=monthly['sample']
        d=pd.concat([old,monthly,d],ignore_index=True);data[name]=d
        write(d,R/'tables'/('comparison_'+name+'.csv'))
    comp=pd.read_csv(T/'composition.csv');comp['period']=np.where(comp['sample']=='overall','2026',comp['sample'])
    old=pd.read_csv(REF/'composition.csv');old=old[old.month.str.startswith('2025')].groupby('driver',as_index=False).n.sum();old['sample']='P2c'
    p3=pd.read_csv(REF/'composition_P3.csv');old=pd.concat([old,p3],ignore_index=True)
    old['denominator']=old.groupby('sample').n.transform('sum');old['share']=old.n/old.denominator;old['period']=old['sample']
    monthly=pd.read_csv(REF/'composition.csv');monthly=monthly[monthly.month.str.startswith('2025')].copy()
    monthly['sample']=monthly.month;monthly['period']=monthly.month;monthly['denominator']=monthly.groupby('month').n.transform('sum');monthly['share']=monthly.n/monthly.denominator
    data['composition']=pd.concat([old,monthly,comp],ignore_index=True);write(data['composition'],R/'tables/comparison_composition.csv')
    catch=pd.read_csv(T/'catchup.csv');catch['period']=np.where(catch['sample']=='overall','2026',catch['sample'])
    olds=[]
    for label in ['P2c','P3']:
        old=pd.read_csv(REF/('catch_'+label+'.csv'));old['sample']=label;old['period']=label;olds.append(old)
    monthly=pd.read_csv(REF/'catch_monthly.csv');monthly=monthly[monthly.month.str.startswith('2025')&(monthly.period=='P2c')].copy();monthly['sample']=monthly.month;monthly['period']=monthly.month
    data['catchup']=pd.concat(olds+[monthly,catch],ignore_index=True);write(data['catchup'],R/'tables/comparison_catchup.csv')
    specs={'composition':(['driver'],['n','share']), 'catchup':(['driver','horizon'],['L_bps','F_bps','L_ratio','F_ratio']),
           'lead':(['horizon','target_scale','subset'],['inc_spot','inc_perp','diff','ratio']),
           'ic_levels':(['horizon','target_scale','subset','target'],['base_ic','full_ic','delta_ic']),
           'ic_directions':(['horizon','target_scale','subset'],['delta_ic_spot','delta_ic_perp','diff','ratio'])}
    rows=[]
    for name,(keys,metrics) in specs.items():
        df=data[name]
        if name=='catchup':df=df[df.driver.isin(GROUPS[1:])]
        for _,r in df[df.period.eq('2026')|df.period.str.startswith('2026-')].iterrows():
            refs=df[df.period.isin(['P2c','P3'])]
            for k in keys:refs=refs[refs[k]==r[k]]
            assert len(refs)==2,(name,r[keys],refs)
            refs=refs.set_index('period')
            for metric in metrics:
                a,b=float(refs.loc['P2c',metric]),float(refs.loc['P3',metric]);v=float(r[metric])
                label='below' if v<min(a,b) else 'above' if v>max(a,b) else 'within range'
                rows.append(dict(analysis=name,period=r.period,metric=metric,value=v,P2c=a,P3=b,range_min=min(a,b),range_max=max(a,b),comparison=label,**{k:r[k] for k in keys}))
    write(pd.DataFrame(rows),R/'tables/range_comparisons.csv')
    return data


if __name__ == '__main__':
    validate('oos2026', months_between('2025-01','2026-11'))
    compare_tables()
