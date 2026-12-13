"""One development evaluator cell per major robustness stage numerical family.

Reference function extraction is confined to tests. These tests do not validate
stage import closure, full reductions, or a blank raw-only production run.
"""
import argparse
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import resource
import sys
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from smoke import reference, module


def main():
    assert os.environ.get('SLURM_JOB_ID')
    p = argparse.ArgumentParser()
    p.add_argument('--reference-code', type=Path, required=True)
    p.add_argument('--reference-data', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    begin = time.perf_counter()
    root = Path(__file__).resolve().parents[2]
    sensitivity = root / 'code/05_sensitivity'
    d = pd.read_parquet(args.reference_data / 'derived/signal_dataset_v1/wf_v21_final23/tasks/2021-01_h5_trees.parquet')
    d = d[d.driver.ne('balanced')].copy()
    y = d.Y_cs_bps_actual.to_numpy(float)
    x = d.Y_cs_bps__frozen__T23.to_numpy(float)
    q = d.Y_cs_bps__frozen__O23.to_numpy(float)
    checks = []

    def equal(name, a, b):
        if isinstance(a, str):
            assert a == b, name
        elif isinstance(a, pd.DataFrame):
            assert a.shape == b.shape and list(a) == list(b)
            for col in a.select_dtypes(include='number'):equal(name+'/'+col,a[col].to_numpy(),b[col].to_numpy())
        elif isinstance(a, dict):
            assert a.keys() == b.keys()
            for key in a:
                if isinstance(a[key], (float,int,np.number,np.ndarray,list,dict)):
                    equal(name+'/'+key,a[key],b[key])
        elif isinstance(a, (tuple,list)):
            assert len(a) == len(b)
            for i,(aa,bb) in enumerate(zip(a,b)):equal(name+'/'+str(i),aa,bb)
        else:
            aa,bb=np.asarray(a,float),np.asarray(b,float)
            assert aa.shape == bb.shape
            passed=np.allclose(aa,bb,atol=1e-9,rtol=1e-8,equal_nan=True)
            checks.append(dict(check=name,passed=bool(passed)))
            assert passed,name

    def pair(relative,names,extra=None):
        new=dict(np=np,pd=pd,rankdata=rankdata,math=math,lru_cache=lru_cache)
        new.update(extra or {})
        old=new.copy()
        reference(root/relative,names,new)
        # Public staged directories differ from original directory names.
        original='code/'+relative.split('/')[-2]+'/'+relative.split('/')[-1]
        reference(args.reference_code/original,names,old)
        return new,old

    new,old=pair('code/05_sensitivity/scale_diag/run.py',['corr','moments','daily','summarize'],dict(SEED=20261554,B=9999))
    equal('scale_three_estimands',new['summarize'](d,x,y),old['summarize'](d,x,y))
    daily=module(sensitivity/'block_sens/kernels.py','kernels').daily
    mn=dict(np=np,pd=pd,rankdata=rankdata)
    reference(root/'code/03_features_models/final23_models/evaluate.py',['moments','corr','metrics'],mn)
    extra=dict(daily=daily,moments=mn['moments'],metrics=mn['metrics'],
               METRICS=['ic','rank_ic','r2_centered','r2_train','quintile_spread','hit_rate'])
    new,old=pair('code/05_sensitivity/leg_data/run.py',['bootstrap','estimate'],extra)
    equal('physical_leg_metrics',new['estimate'](d,y,x,np.zeros(len(y)),7,20261554),
          old['estimate'](d,y,x,np.zeros(len(y)),7,20261554))

    pf=d[['day','driver']].copy()
    for leg,target in [('spot','cs'),('perp','cp')]:
        pf['y_'+leg]=d[f'Y_{target}_bps_actual'].astype(float)
        pf['x_'+leg]=d[f'Y_{target}_bps__frozen__T23'].astype(float)
    new,old=pair('code/05_sensitivity/pred_fall/compute.py',
                 ['corr','daily','draws','ci','metrics'],
                 dict(SEED=20261752,B=9999,GROUPS=['spot_dominant','perp_dominant']))
    equal('spotfall_and_quartile_evaluator',new['metrics'](pf,'2021-01',['spot','perp']),
          old['metrics'](pf,'2021-01',['spot','perp']))
    # Identical common size cutpoints and left boundary assignment.
    cuts=d.D.quantile([.25,.5,.75]).to_numpy()
    equal('quartile_common_cutpoints',cuts,np.quantile(d.D,[.25,.5,.75]))

    new,old=pair('code/05_sensitivity/od_interact/run.py',['prepare','corr','draws'],dict(SEED=20261552,REPS=9999))
    X=pd.DataFrame({'x':x,'invD':1/d.D.to_numpy()})
    tr=np.arange(len(X))<len(X)*.8
    equal('inverse_D_train_only_design',new['prepare'](X,tr,~tr),old['prepare'](X,tr,~tr))
    a=np.arange(31*6,dtype=float).reshape(31,6)
    equal('od_paired_draws',np.concatenate(list(new['draws'](a))),np.concatenate(list(old['draws'](a))))
    new,old=pair('code/05_sensitivity/ratio_robust/compute.py',['weighted_stats'])
    rng=np.random.default_rng(20261752)
    ratios=np.sort(x[:300]/d.D.to_numpy()[:300]);di=np.arange(len(ratios))%31
    w=rng.integers(0,4,size=31);total=np.dot(ratios,w[di])
    equal('ratio_weighted_median_trim',new['weighted_stats'](ratios,di,w,total),old['weighted_stats'](ratios,di,w,total))
    # Compare with explicitly expanded events, independent of either implementation.
    expanded=np.repeat(ratios,w[di]);trim=len(expanded)//100
    equal('ratio_independent_integer_expansion',new['weighted_stats'](ratios,di,w,total),
          (np.median(expanded),expanded[trim:len(expanded)-trim].mean()))
    new,old=pair('code/05_sensitivity/ffill_entry/evaluate.py',['weights'],dict())
    equal('forward_fill_entry_day_weights',new['weights'](31,20261553),old['weights'](31,20261553))
    new,old=pair('code/03_features_models/final23_diag/fast_bootstrap.py',['draw_weights','weighted_bootstrap'])
    wboot=new['weighted_bootstrap']
    new,old=pair('code/03_features_models/final23_diag/evaluate.py',['moments','metric','cell'],dict(weighted_bootstrap=wboot))
    equal('diagnostic_referee_ablations',new['cell'](d.day.to_numpy(),y,x,q,7),old['cell'](d.day.to_numpy(),y,x,q,7))
    # REF1 uses paired model arrays, original nine baselines and seed 20261554.
    sys.modules['evaluate']=SimpleNamespace(corr=mn['corr'])
    cn,co=pair('code/05_sensitivity/referee_pkg1/common_ref.py',
               ['boot','vals','daily12'],dict(f=SimpleNamespace(daily=daily),moments=mn['moments']))
    models=['naive_D','dev_only','ret_only','dev_ret','O23','T23','ols_inter','ols_spline','ols_inter_spline']
    extra={name:cn[name] for name in ['boot','vals','daily12']}
    extra.update(MODELS=models,OLD_PERIOD={})
    new,old=pair('code/05_sensitivity/referee_pkg1/evaluate_a.py',['array','cell'],extra)
    ref1=pd.read_parquet(args.reference_data/'derived/wf_v33_referee_pkg1/predictions/2021-01.parquet')
    ref1=ref1[ref1.driver.ne('balanced')]
    equal('referee_nine_models',new['cell'](ref1,'PILOT','combined','following','bps'),
          old['cell'](ref1,'PILOT','combined','following','bps'))
    # Boundary labels and catchup metrics use the same explicit event population.
    thresholds={'main':(1/3,2/3),'40_60':(.4,.6),'25_75':(.25,.75),'50_50':(.5,.5)}
    # The original sensitivity source is stored under results in the private tree.
    ln=dict(np=np,THRESHOLDS=thresholds)
    lo=ln.copy()
    reference(sensitivity/'sensitivity/compute.py',['labels'],ln)
    reference(args.reference_code/'results/2026-12-06_sensitivity/compute.py',['labels'],lo)
    for name in thresholds:
        labels=np.array([0.,.25,1/3,.4,.5,.6,2/3,.75,1.])
        assert np.array_equal(ln['labels'](labels,name),lo['labels'](labels,name)),name
        checks.append(dict(check='label_boundaries/'+name,passed=True))
    cv=module(sensitivity/'sensitivity/convergence_kernels.py','catchup')
    cx=dict(np=np,pd=pd,COLS=cv.COLS,METRICS=cv.METRICS,REPS=9999,_weights={})
    reference(args.reference_code/'code/convergence_v12/common.py',
              ['daily','values','weights','summarize'],cx)
    events=d[['day','D']].copy()
    spot=d.driver.eq('spot_dominant').to_numpy()
    events['L5']=np.where(spot,d.Y_cs_bps_actual,d.Y_cp_bps_actual)
    events['F5']=np.where(spot,d.Y_cp_bps_actual,d.Y_cs_bps_actual)
    equal('label_catchup',cv.summarize(cv.daily(events,5),5,7,{}),
          cx['summarize'](cx['daily'](events,5),5,7,{}))
    args.out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(checks).to_csv(args.out/'cells.csv',index=False)
    summary=dict(job=os.environ['SLURM_JOB_ID'],passed=True,checks=len(checks),
                 seconds=time.perf_counter()-begin,maxrss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                 provenance='one historical development evaluator cell; no production receipt')
    (args.out/'cells.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
