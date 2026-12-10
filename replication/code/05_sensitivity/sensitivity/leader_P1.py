"""Supplement main-threshold P1 leader ratio, without modifying prior tables."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import compute as calc
from pathlib import Path
import hashlib,json,os,time
import numpy as np
import pandas as pd
assert os.environ.get('SLURM_JOB_ID')
calc.initialize()
OUT=calc.OUT;T=calc.TAB;WORK=calc.WORK
ep=WORK/'events.parquet'
reference=calc.BASE/'results/2026-12-03_convergence_monthly/tables/period.csv'
source_sets=T/'source_sets.csv'
input_paths=[ep,reference,source_sets,Path(__file__),OUT/'compute.py',OUT/'leader_P1.sbatch',calc.BASE/'code/convergence_v12/common.py']
stats={str(p):(p.stat().st_size,p.stat().st_mtime_ns) for p in input_paths}
e=pd.read_parquet(ep)
old=pd.read_csv(reference);old=old[(old.period=='P0')&(old.horizon==5)&(old.D_bin=='all')]
rows=[];checks=[]
for period,start,source in [('P1','2021-01-01','event_period_P1_2021'),('P1_legacy2020','2020-01-01','event_period_P1')]:
 d=e[e.day.ge(start)&e.day.lt('2022-07-08')].copy()
 assert (calc.labels(d.q.to_numpy(),'main')==d.driver).all()
 d['L5']=np.where(d.driver.eq('spot_dominant'),d.CS,d.CP)
 d['F5']=np.where(d.driver.eq('spot_dominant'),d.CP,d.CS)
 for driver in ['perp_dominant','spot_dominant']:
  z=d[d.driver.eq(driver)]
  daily=calc.cv['daily'](z,5)
  result=calc.cv['summarize'](daily,5,7,dict(period=period,driver=driver,horizon=5))
  independent=z.L5.sum()/z.D.sum()
  checks.append(dict(check='independent event sum ratio',period=period,driver=driver,column='L_ratio',new=result['L_ratio'],reference=independent,abs_error=abs(result['L_ratio']-independent),passed=abs(result['L_ratio']-independent)<1e-9,reference_source=str(ep)))
  ref=old[old.driver.eq(driver)].iloc[0]
  applicable=period=='P1_legacy2020'
  errs=[]
  if applicable:
   for column in ['n','sum_D','sum_L','L_ratio','L_ratio_lo','L_ratio_hi']:
    err=abs(result[column]-ref[column]);errs.append(err)
    checks.append(dict(check='old P0 exact reconciliation',period=period,driver=driver,column=column,new=result[column],reference=ref[column],abs_error=err,passed=err<1e-9,reference_source=str(reference)))
  rows.append(dict(threshold='main',low=1/3,high=2/3,period=period,start_inclusive=start,end_exclusive='2022-07-08',driver=driver,horizon=5,definition='sum_L / sum_D',n=int(result['n']),sum_D=result['sum_D'],sum_L=result['sum_L'],L_ratio=result['L_ratio'],L_ratio_lo=result['L_ratio_lo'],L_ratio_hi=result['L_ratio_hi'],observed_days=result['observed_days'],block_days=result['block_days'],bootstrap_reps=result['bootstrap_reps'],seed=result['seed'],source_set=source,event_cache=str(ep),reference_source=str(reference),reference_period='P0',reference_L_ratio=ref.L_ratio,reference_L_ratio_lo=ref.L_ratio_lo,reference_L_ratio_hi=ref.L_ratio_hi,L_ratio_minus_legacyP0=result['L_ratio']-ref.L_ratio,reconciliation_applicable=applicable,reconciliation_passed=all(x<1e-9 for x in errs) if applicable else '',reconciliation_max_abs_error=max(errs) if applicable else np.nan))
pd.DataFrame(rows).to_csv(T/'label_leader_P1.csv',index=False)
pd.DataFrame(checks).to_csv(T/'label_leader_P1_reconciliation.csv',index=False)
assert all(r['passed'] for r in checks),checks
for path,st in stats.items():assert (Path(path).stat().st_size,Path(path).stat().st_mtime_ns)==st,path
legacy=[r for r in checks if r['check']=='old P0 exact reconciliation']
meta=dict(job=os.environ['SLURM_JOB_ID'],post_hoc=True,reps=9999,block_days=7,seed=20261752,checks=len(checks),legacy_checks=len(legacy),max_abs_error=max(r['abs_error'] for r in legacy),passed=True,inputs=[dict(path=str(p),size_bytes=stats[str(p)][0],mtime_ns=stats[str(p)][1],sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in input_paths])
(T/'label_leader_P1_provenance.json').write_text(json.dumps(meta,indent=2))
text=['# P1 leader contribution relative to the initial deviation','',
 'Main thresholds: q>=2/3 is spot-led and q<=1/3 is perpetual-led. h=5 and L_ratio=sum(L)/sum(D); L=CS for spot-led and L=CP for perpetual-led events. The original hist_ok_h1 eligibility is retained.', '',
 'P1 runs from 2021-01-01 through 2022-07-07; P1_legacy2020 starts on 2020-01-01. Both use non-circular seven-day blocks, 9,999 draws and seed 20261752, retaining the original observed-day axis.', '',
 pd.DataFrame(rows)[['period','driver','n','sum_D','sum_L','L_ratio','L_ratio_lo','L_ratio_hi']].to_markdown(index=False,floatfmt='.9f'), '',
 'Values come from tables/label_leader_P1.csv. source_set identifies the event and lag paths in tables/source_sets.csv; event_cache is the verified cache read in this calculation.', '',
 f"All {len(legacy)} legacy-window comparisons pass; maximum absolute error {meta['max_abs_error']:.12g}, tolerance 1e-9. Counts, sum_D, sum_L, L_ratio and interval endpoints match P0/horizon=5/D_bin=all driver rows in convergence_monthly period.csv. The paper P1 window differs, so its difference from old P0 is reported separately.", '',
 'Four direct event-sum ratio checks pass. Values, references, errors and sources are in tables/label_leader_P1_reconciliation.csv. Input files remain unchanged; hashes, modification times and job ids are in tables/label_leader_P1_provenance.json.', '',
 'Job id: '+os.environ['SLURM_JOB_ID']+'. This is a post hoc sensitivity check; the paper, ledger and main rules remain unchanged.', '']
(OUT/'leader_P1_supplement.md').write_text('\n'.join(text))
print(json.dumps(dict(job=os.environ['SLURM_JOB_ID'],checks=len(checks),max_abs_error=meta['max_abs_error'],passed=True)))
