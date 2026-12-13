"""Paper-window P1 for the label tables, independent arithmetic verification and a compact source-backed README (Slurm).

Runs after sensitivity/compute.py. The convergence reference (compute.py) starts P1 on 2020-01-01; the paper's P1 starts on
2021-01-01. This step keeps the legacy window as P1_legacy2020 and adds the paper window as P1, so every later reader
(ratio_robust.finalize, the ledger) sees the paper definition under the name P1."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
from pathlib import Path
import hashlib,json,os,resource
import numpy as np
import pandas as pd
BASE=Path(_fin_config.resolve('repo', ''))
OUT=BASE/'results/2026-12-06_sensitivity';T=OUT/'tables'
WORK=Path(_fin_config.resolve('data', 'derived/signal_dataset_v1/wf_v32_sensitivity'))
assert os.environ.get('SLURM_JOB_ID')
assert (WORK/'COMPLETED.json').exists()
def read(name):return pd.read_csv(T/(name+'.csv'))
c,f,i,b,l=[read(s) for s in ['label_composition','label_catchup','label_tree_ic','block_model_metrics','block_lead_ratio']]
e=pd.read_parquet(WORK/'events.parquet');p=pd.read_parquet(WORK/'predictions.parquet')
# The paper's P1 starts in 2021; the legacy convergence reference starts in
# 2020. Preserve the exact legacy reconciliation, and compute the requested
# paper window explicitly, without modifying either upstream source.
import compute as calc
from p1_window import paper_p1
calc.initialize()
srcs=read('source_sets')
c,f,srcs,window=paper_p1(calc,e,c,f,srcs)
srcs.to_csv(T/'source_sets.csv',index=False)
c.to_csv(T/'label_composition.csv',index=False);f.to_csv(T/'label_catchup.csv',index=False)
window.to_csv(T/'P1_window_comparison.csv',index=False)
recon=read('baseline_reconciliation');sel=recon['check'].str.startswith('catchup_main_P1_')
recon.loc[sel,'check']=recon.loc[sel,'check'].str.replace('catchup_main_P1_','catchup_main_P1_legacy2020_',regex=False)
recon.to_csv(T/'baseline_reconciliation.csv',index=False)
verify=[]
def record(name,error,tol=1e-9):verify.append(dict(check=name,max_abs_error=float(error),tolerance=tol,passed=bool(error<tol)))
record('three label shares sum to one',abs(c.groupby(['threshold','period']).share.sum()-1).max())
record('three label counts equal denominator',abs(c.groupby(['threshold','period']).n.sum()-c.groupby(['threshold','period']).denominator.first()).max())
record('model interval widths',abs(b.hi-b.lo-b.width).max())
record('lead interval widths',abs(l.hi-l.lo-l.width).max())
thresholds={'main':(1/3,2/3),'40_60':(.4,.6),'25_75':(.25,.75),'50_50':(.5,.5)}
for name,(low,high) in thresholds.items():
 q=p.q.to_numpy();spot=q>high if low==high else q>=high;perp=q<low if low==high else q<=low;valid=spot|perp
 for period,pm in [('2021-2025',p.day.lt('2026-01-01').to_numpy()),('2026',p.day.ge('2026-01-01').to_numpy())]:
  ix=valid&pm
  for role in ['following','leading']:
   cs=spot if role=='leading' else perp
   y=np.where(cs,p.Y_cs_bps_actual,p.Y_cp_bps_actual)[ix]
   x=np.where(cs,p.Y_cs_bps__frozen__T23,p.Y_cp_bps__frozen__T23)[ix]
   independent=np.corrcoef(y,x)[0,1]
   ref=i[(i.threshold==name)&(i.period==period)&(i.role==role)].iloc[0].ic
   record('independent Pearson '+name+' '+period+' '+role,abs(independent-ref))
  z=e[e.day.ge('2026-01-01') if period=='2026' else (e.day.ge('2021-01-01')&e.day.lt('2026-01-01'))]
  qs=z.q.to_numpy();sp=qs>high if low==high else qs>=high;pp=qs<low if low==high else qs<=low
  for driver,ix,y in [('spot_dominant',sp,z.CP),('perp_dominant',pp,z.CS)]:
   independent=y.to_numpy()[ix].sum()/z.D.to_numpy()[ix].sum()
   ref=f[(f.threshold==name)&(f.period==period)&(f.driver==driver)].iloc[0].F_ratio
   record('independent ratio of event sums '+name+' '+period+' '+driver,abs(independent-ref))
for period in ['2021-2025','2026']:
 z=p[(p.day.ge('2026-01-01') if period=='2026' else p.day.lt('2026-01-01'))&p.driver.ne('balanced')]
 y=np.where(z.driver.eq('perp_dominant'),z.Y_cs_bps_actual,z.Y_cp_bps_actual)
 x=np.where(z.driver.eq('perp_dominant'),z.Y_cs_bps__frozen__T23,z.Y_cp_bps__frozen__T23)
 o=np.where(z.driver.eq('perp_dominant'),z.Y_cs_bps__frozen__O23,z.Y_cp_bps__frozen__O23)
 independent={'tree_follow_ic':np.corrcoef(y,x)[0,1],'tree_minus_OLS_ic':np.corrcoef(y,x)[0,1]-np.corrcoef(y,o)[0,1],'tree_follow_r2_centered':1-((y-x)**2).sum()/((y-y.mean())**2).sum()}
 for metric,value in independent.items():record('independent direct metric '+period+' '+metric,abs(b[(b.period==period)&(b.metric==metric)].value-value).max())
record('all baseline references',read('baseline_reconciliation').abs_error.max())
pd.DataFrame(verify).to_csv(T/'independent_validation.csv',index=False)
assert all(r['passed'] for r in verify)


def md(d):return d.to_markdown(index=False,floatfmt='.6f')
lines=['# Post-hoc sensitivity of the leader cut-points and the day-block length','',
 'This analysis keeps the registered main rule. The 2026 data are now open; this sensitivity analysis is post hoc and is not a new out-of-sample test. All estimates are for h=5; IC and R-squared refer to the bp target, and the lead ratio is also given divided by D.','',
 '## Reconciliation and definitions','',]
gate=json.loads((WORK/'BASELINE_PASSED.json').read_text());run=json.loads((WORK/'COMPLETED.json').read_text())
lines += [f"The main rule reconciles value by value against the stored results: all {gate['checks']} checks pass with maximum absolute error {gate['max_abs_error']:.3g} (tolerance 1e-9); the extended cut-points and block lengths were computed only after that gate passed. All {len(verify)} independent verifications pass; the direct event-level Pearson correlations and ratios of event sums cover the 2021-2025 total and 2026 for every cut-point.",'',
 'Samples and dates: P1 runs from 2021-01-01 to 2022-07-07; P2 from 2022-07-08 to 2023-03-21; P3 from 2023-03-22 to 2025-12-31; P3a/b/c end in 2023, 2024 and 2025. 2026 covers January to November. P1_legacy2020 (starting 2020-01-01) is kept to reconcile with the original convergence table. Event descriptions use the qualified events (hist_ok_h1); forecasts use the saved prediction rows.', '',
 'q is recomputed from max(spot_push_bps,0) / [max(spot_push_bps,0)+max(perp_push_bps,0)] and checked row by row against the q and the main label saved in the event table. Cut-points: main=(1/3,2/3), 40_60=(0.4,0.6), 25_75=(0.25,0.75), 50_50=(0.5,0.5). The denominator of the three label shares includes balanced events; a new label only remaps the roles and changes which events are included, the forecasts stay frozen and the models were not retrained on the new labels. In the 50/50 rule q=0.5 is balanced.', '',
 'Catch-up F_ratio = sum of the follower-leg contribution / sum of D. The sign convention follows convergence_v12: CS=sign*ys_h5, CP=-sign*yp_h5. The prediction IC contains only the two dominant labels; the follower leg is CP for spot-led and CS for perp-led events. The R-squared against the own-mean baseline is 1-sum((y-yhat)^2)/sum((y-ybar)^2); the bootstrap re-estimates ybar in every draw.', '',
 'All bootstraps use 9,999 draws, 95% percentile intervals, non-circular consecutive day blocks and a tail block truncated once n days are drawn. The original code keeps the observed date axis: days without events after filtering are not filled with zeros, so the block length is counted in adjacent event days of the filtered sample. The seeds of each statistic are kept: development forecasts 20261554; 2026 forecasts 20261256; catch-up 20261752; lead ratio 20261252. Trees and OLS share one set of draws; the difference is formed per draw before taking quantiles.', '',
 'The lead ratio follows the lag-only definition of legacy K5 in rerun23_lead: for each leg the SSE improvement from own to both lags is divided by the training L0 SSE and multiplied by 100 to give the increment; the ratio is the spot-leg increment over the perp-leg increment. It is not a ratio of tree ICs. Its existing monthly implementation also fixes 7 days; the 3-day monthly reconciliation of this task refers to the existing monthly intervals of the tree model.', '',
 '## Cut-point results','',
 'The following summarises the 2021-2025 total and 2026; all periods and P3a/b/c are in the three label tables.', '']
summary=[]
for period in ['2021-2025','2026']:
 for name in thresholds:
  z=c[(c.period==period)&(c.threshold==name)].set_index('driver');zz=i[(i.period==period)&(i.threshold==name)].set_index('role');ff=f[(f.period==period)&(f.threshold==name)].set_index('driver')
  summary.append(dict(period=period,threshold=name,spot_share=z.loc['spot_dominant','share'],perp_share=z.loc['perp_dominant','share'],balanced_share=z.loc['balanced','share'],follow_ic=zz.loc['following','ic'],lead_ic=zz.loc['leading','ic'],perp_led_catchup=ff.loc['perp_dominant','F_ratio'],spot_led_catchup=ff.loc['spot_dominant','F_ratio']))
lines += [md(pd.DataFrame(summary)),'', 'Sources: share from label_composition.csv, ic from label_tree_ic.csv, F_ratio from label_catchup.csv; filter by period, cut-point, role or driver as in the tables. Catch-up intervals are in F_ratio_lo/hi.', '', '## Block-length results','',
 'The table gives the interval and its width for each block length; the point estimate does not change with the block length, and a wider interval means more uncertainty under this resampling.','',md(b[['period','metric','block_days','value','lo','hi','width']].sort_values(['period','metric','block_days'])), '',
 'Source: block_model_metrics.csv. The null value of a difference is 0; the zero of R-squared means no improvement over the own-mean baseline.', '',
 md(l[['period','scale','block_days','value','lo','hi','width','denominator_ci_contains_zero']].sort_values(['period','scale','block_days'])), '',
 'Source: block_lead_ratio.csv; the reference of the ratio is 1; the interval of the denominator increment and the share of non-positive draws are kept in the same table.', '',
 '## Deviations and caveats','',
 'The P3 total tree IC has no direct row in the existing final23 period_metrics.csv; it was recomputed and is reported separately, and the P3a/b/c correlations were not averaged in its place. The existing convergence table P0 starts in 2020, unlike the paper P1 that starts in 2021: here P1 always starts in 2021 as in the paper, and P1_legacy2020 is kept for reconciliation; n, sum of D, F_ratio and the difference of the two windows are in P1_window_comparison.csv. The catch-up values of P1 from 2021 have no existing direct reference over the same window; values over a different window are not passed off as an exact reproduction.', '',
 'Long blocks depend on the date-axis convention; after days without events are skipped, a "30-day block" can cover more than 30 calendar days. The lead ratio can have a very wide interval when the denominator is near zero, so read it together with denominator_lo/hi and the share of non-positive draws; the number of cells whose denominator interval crosses 0 is '+str(int(l.denominator_ci_contains_zero.sum()))+'.', '',
 'This is a label-mapping sensitivity with fixed forecasts; it does not show that retraining the models after changing the cut-points would give the same result. All cut-points and block lengths are reported as preset; no new main rule was chosen from the results.', '',
 '## Source of every number and file list','',
 '| File | Content and source |','|---|---|',
 '| label_composition.csv | n, denominator (balanced included) and share per cut-point x period x three labels; source_set links to source_sets.csv |',
 '| label_catchup.csv | sum F, sum D, F_ratio, 7-day interval and seed per cut-point x period x two dominant labels; source_set points to the event and lag files |',
 '| label_tree_ic.csv | frozen-tree bp IC and sample size per cut-point x period x two roles; source_set points to the physical-leg forecasts and label events |',
 '| block_model_metrics.csv | point value, interval, width and seed for 2 samples x 5 block lengths x 3 metrics; source_set points to the forecast files |',
 '| block_lead_ratio.csv | lag-only ratio interval and denominator diagnostics for 3 periods x 2 units x 5 block lengths; source_set points to the frozen lag-only forecasts |',
 '| baseline_reconciliation.csv | new value, reference, absolute error, tolerance, status and reference_source of every check of the main rule |',
 '| independent_validation.csv | direct event-level Pearson, ratio of sums and structural identities recomputed |',
 '| input_quality.csv | monthly q recomputation error, main-label differences, counts at the boundaries such as q=0.5, and disclosure of missing direct references |',
 '| P1_window_comparison.csv | item-by-item difference of the four cut-points between the paper start (2021) and the old convergence start (2020) |',
 '| input_manifest.csv / source_sets.csv | absolute paths, sizes and mtime_ns of the files read; per-result source_set to the exact input paths |',
 '| code_manifest.csv | SHA256 of the computation scripts and the frozen reference code |',
 '| compute.py / finish.py / closeout.py | reproducible computation, independent verification and the delivery audit |', '',
 'All CSV files are under tables/; full precision is in the CSV. The input manifest also covers the existing tables used for direct reconciliation; the original files were not written. The code writes results only to the designated directories; events.parquet, predictions.parquet and lag_*.parquet in the work directory are derived caches of this read-only input, and BASELINE_PASSED.json and COMPLETED.json record the stage gate and the completion.', '',
 'Compute job: '+str(run['job'])+'; verification and README job: '+os.environ['SLURM_JOB_ID']+'. Memory and run time are in the completion record of the work directory.', '']
findings=[]
for period in ['2021-2025','2026']:
 z=i[(i.period==period)&(i.role=='following')]
 d=b[(b.period==period)&(b.metric=='tree_minus_OLS_ic')]
 findings.append(f"{period}: the follower-leg tree IC is {z.ic.min():.6f} to {z.ic.max():.6f} across the four cut-points; the lower end of the tree-minus-OLS IC difference interval is {d.lo.min():.6f} to {d.lo.max():.6f} across the five block lengths.")
for period in ['P1','P3c','2026']:
 z=l[(l.period==period)&(l.scale=='bps')]
 crossing=z[(z.lo<=1)&(z.hi>=1)].block_days.sort_values().astype(str).tolist()
 findings.append(f"{period}: the point estimate of the lag-only bp lead ratio is {z.value.iloc[0]:.6f}; block lengths whose interval contains 1: {', '.join(crossing) if crossing else 'none'}.")
lines[3:3]=['The conclusions below hold only for the stated cut-points and block lengths; sources are label_tree_ic.csv, block_model_metrics.csv and block_lead_ratio.csv:','']+findings+['']
(OUT/'README.md').write_text('\n'.join(lines))
(WORK/'VERIFIED.json').write_text(json.dumps(dict(job=os.environ['SLURM_JOB_ID'],checks=len(verify),passed=True,peak_rss_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),indent=2))
cm=read('code_manifest')
cm=pd.concat([cm,pd.DataFrame([dict(path=str(Path(__file__)),sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())])],ignore_index=True)
cm.to_csv(T/'code_manifest.csv',index=False)
print('VERIFIED',len(verify))
