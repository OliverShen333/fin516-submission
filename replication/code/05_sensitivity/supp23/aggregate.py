# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
from common import *
def part(h):
 init();t0=time.perf_counter();d=pd.concat([pd.read_parquet(OUT/'monthly'/f'{m}_h{h}.parquet') for m in VAL],ignore_index=True)
 assert d.event_id.is_unique and (d.start+60<=END).all()
 ins=pd.concat([pd.read_csv(OUT/'parts'/f'in_{m}.csv') for m in VAL],ignore_index=True);rows=[]
 for t in TARGETS:
  y=d[t+'_actual'].to_numpy(float);x=d[t+'__frozen__O23'].to_numpy(float);l0=d[t+'_L0'].to_numpy(float)
  days,a=f23.daily(d,moments(y,x,l0));v=metrics(a.sum(0));bs=np.concatenate([metrics(s) for s in boot(a,h)])
  ci=np.quantile(bs,[.025,.975],axis=0);month=[]
  for m,dd in d.groupby('month',sort=False):month.append(point(dd,t))
  month=np.asarray(month);rr=ins[(ins.horizon==h)&(ins.target==t)]
  row=dict(rule='main',horizon=h,target=t,layer='FULL1s',model='O23',feature_set='final23',sample='common_h60_boundary_all_drivers',r2_in_mean=rr.r2_in.mean(),pooled_oos_r2=v[2],mean_monthly_r2=month[:,2].mean(),months_positive=int((month[:,2]>0).sum()),ic_in_mean=rr.ic_in.mean(),ic_pooled=v[0],ic_rank_in_mean=np.nan,ic_rank_val_mean=month[:,1].mean(),n_test=len(d),days=len(days),reps=9999,block_days=7,seed=20261205+10*h,zero_target_n=int((y==0).sum()),interval_scope='pointwise; fixed pooled ranks for RankIC')
  for j,name in enumerate(['ic','rank_ic','r2_train','r2_centered']):row[name]=v[j];row[name+'_lo']=ci[0,j];row[name+'_hi']=ci[1,j]
  rows.append(row)
 savecsv(rows,OUT/'parts'/f'horizon_h{h}.csv');print('HORIZON_DONE',h,time.perf_counter()-t0,flush=True)
def finish():
 init();new=pd.concat([pd.read_csv(OUT/'parts'/f'horizon_h{h}.csv') for h in HS],ignore_index=True)
 savecsv(new,TABLES/'horizon_decay_o23.csv')
 legacy=pd.read_csv(BASE/'results/2026-12-01_missing_data_rule/summary/K5/pooled_r2.csv')
 legacy=legacy[(legacy.rule=='main')&(legacy.layer=='FULL1s')&legacy.target.isin(TARGETS)].copy();assert len(legacy)==20
 legacy['feature_set']='legacy36';legacy['sample']='legacy_published_horizon_specific_boundary';legacy['source']='results/2026-12-01_missing_data_rule/summary/K5/pooled_r2.csv'
 savecsv(pd.concat([new,legacy],ignore_index=True),TABLES/'horizon_decay_comparison_long.csv')
 parallel=new.merge(legacy,on=['rule','horizon','target'],suffixes=('_final23','_legacy36'),validate='one_to_one')
 for c in ['pooled_oos_r2','ic_pooled','r2_in_mean']:
  parallel['delta_'+c]=parallel[c+'_final23']-parallel[c+'_legacy36']
 parallel['delta_r2_train_pp']=parallel.delta_pooled_oos_r2*100
 savecsv(parallel,TABLES/'horizon_decay_comparison.csv')
 comp=pd.concat([pd.read_csv(TABLES/f'composition_o23_h{h}.csv') for h in [1,5]],ignore_index=True)
 savecsv(comp,TABLES/'composition_adjusted_o23.csv')
 old=pd.read_csv(BASE/'results/2026-12-02_regime_variation/tables/composition_adjusted.csv')
 old=old[old.horizon.isin([1,5])&old.target.isin(['Y_cs_norm','Y_cs_bps'])&(old.layer=='FULL1s')].assign(feature_set='legacy36',reference='pooled_P0_P1_P2')
 savecsv(pd.concat([comp,old],ignore_index=True),TABLES/'composition_comparison_long.csv')
 steps=comp[comp.comparison=='P1-P0'].merge(old[old.comparison=='P1-P0'],on=['horizon','target','comparison'],suffixes=('_final23','_legacy36'),validate='one_to_one')
 for c in ['raw_step','adjusted_step']:
  steps[c+'_legacy36_pp']=steps[c+'_legacy36']*100;steps['delta_'+c+'_pp']=100*(steps[c+'_final23']-steps[c+'_legacy36'])
 savecsv(steps,TABLES/'composition_comparison.csv')
 checks=[];refits=pd.concat([pd.read_csv(OUT/'checks'/f'refit_{m}.csv') for m in VAL],ignore_index=True)
 savecsv(refits,TABLES/'monthly_refit_reconciliation.csv')
 checks.append(dict(check='monthly_h1_h5_prediction_baseline_actual',n=len(refits),max_abs_diff=refits.max_abs_diff.max(),passed=bool(refits.passed.all())))
 inputs=[json.loads((OUT/'checks'/f'input_{m}.json').read_text()) for m in MONTHS]
 savejson(TABLES/'input_manifest.json',inputs)
 count=sum(x['n_k5s'] for x in inputs if x['month'] in VAL);excluded=sum(x['h60_boundary_excluded'] for x in inputs if x['month'] in VAL)
 checks.append(dict(check='original_1587304_events',n=count,passed=count==1587304))
 checks.append(dict(check='common_h60_count',n=int(new.n_test.iloc[0]),excluded=excluded,passed=bool((new.n_test==count-excluded).all())))
 # Direct equality of all five horizon event-id arrays, and source prediction order.
 for m in VAL:
  a=None
  for h in HS:
   ids=pd.read_parquet(OUT/'monthly'/f'{m}_h{h}.parquet',columns=['event_id']).event_id.to_numpy()
   if a is None:a=ids
   else:assert np.array_equal(a,ids)
 checks.append(dict(check='same_event_ids_all_horizons',n=60*5,passed=True))
 leakage=[json.loads((OUT/'timing'/f'{m}.json').read_text()) for m in VAL]
 savecsv(leakage,TABLES/'leakage.csv')
 checks.append(dict(check='training_only_12months_purge_final23',n=len(leakage),min_purge_s=min(x['purge_s'] for x in leakage),passed=all(x['purge_s']>=3600 and len(x['preprocess_months'])==12 and max(x['preprocess_months'])<x['validation_month'] and x['features']==f23.FULL for x in leakage)))
 paths=[p for rec in inputs for p in rec['paths']]
 checks.append(dict(check='input_whitelist_no2026',n=len(paths),passed=all(rec['month'] in MONTHS for rec in inputs) and not any('/lockbox_2026/' in p or '/ext2026/' in p or Path(p).stem>'2025-12' for p in paths)))
 for h in [1,5]:
  c=pd.read_csv(TABLES/f'legacy_composition_reconciliation_h{h}.csv');checks.append(dict(check=f'legacy_composition_h{h}',n=len(c),max_abs_diff=c.max_abs_diff.max(),passed=bool(c.passed.all())))
 c=pd.read_csv(TABLES/'original_h1_h5_reconciliation.csv');checks.append(dict(check='original_pooled_ic_centeredR2',n=len(c),max_abs_diff=c.abs_diff.max(),passed=bool(c.passed.all())))
 # Frozen cells are independently reconciled to published composition_cells.csv.
 cfg=json.loads((BASE/'results/2026-12-02_regime_variation/composition_config.json').read_text())
 import composition
 ns=composition.namespace();old=ns['readpred'] if False else None
 cols=['event_id','day','D','driver','act_common']
 d=pd.concat([pd.read_parquet(ROOT/'wf_v9_K5S_roll/tasks'/f'{m}_h1_main_preds.parquet',columns=cols) for m in VAL],ignore_index=True)
 original_cells=ns['basecells'](d,cfg['cuts']);cellref=pd.read_csv(BASE/'results/2026-12-02_regime_variation/tables/composition_cells.csv')
 for p in ns['PERIODS']:
  counts=np.bincount(original_cells[ns['mask'](d,p)],minlength=45)
  rr=cellref[cellref.period==p].sort_values('base_cell');assert np.array_equal(counts,rr.n.to_numpy()) and np.array_equal(cfg['mapping'],rr.merged_cell.to_numpy())
 checks.append(dict(check='frozen_cell_counts_mapping',n=len(cellref),passed=True))
 savecsv(checks,TABLES/'acceptance.csv');assert all(x['passed'] for x in checks)
 savecsv([dict(original_events=count,h60_boundary_excluded=excluded,common_events=count-excluded,balanced_original=count-1549010)],TABLES/'sample_counts.csv')
 boundary=[];no_trade={h:[0,0] for h in HS}
 for m in VAL:
  cols=['event_id','start']+[f'tzero_{leg}_h{h}' for h in HS for leg in 'sp']
  cc=pd.read_parquet(OUT/'cache'/f'{m}.parquet',columns=cols);keep=(cc.start+60<=END).to_numpy()
  boundary.extend(cc.loc[~keep,['event_id','start']].assign(month=m).to_dict('records'))
  for h in HS:
   for j,leg in enumerate('sp'):no_trade[h][j]+=int(cc.loc[keep,f'tzero_{leg}_h{h}'].sum())
 savecsv(boundary,TABLES/'h60_boundary_events.csv')
 savecsv([dict(horizon=h,spot_no_future_trade_n=v[0],perp_no_future_trade_n=v[1],events_retained=True,common_n=count-excluded) for h,v in no_trade.items()],TABLES/'no_future_trade_counts.csv')
 print('ACCEPTANCE',checks,flush=True)
if __name__=='__main__':
 if sys.argv[1]=='finish':finish()
 else:part(HS[int(os.environ['SLURM_ARRAY_TASK_ID'])])
