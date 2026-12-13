# Resolve all research inputs and outputs through the public configuration.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
"""Merge eval outputs into tables/, stability bins, window failure list, reconciliation vs existing period/monthly metrics."""
from common import *
def main():
 tb=RESULT/'tables';ev=OUT/'eval'
 month=pd.concat([pd.read_csv(ev/f'month_{m}.csv') for m in MONTHS],ignore_index=True)
 period=pd.concat([pd.read_csv(p) for p in sorted(ev.glob('period_*.csv'))],ignore_index=True);dbin=pd.concat([pd.read_csv(p) for p in sorted(ev.glob('dbin_*.csv'))],ignore_index=True);legs=pd.concat([pd.read_csv(p) for p in sorted(ev.glob('legs_*.csv'))],ignore_index=True)
 assert month.month.nunique()==60 and period.period.nunique()==6
 for name,df in [('monthly_metrics_mlp',month),('period_metrics_mlp',period),('dbin_mlp',dbin),('legs_mlp',legs)]:
  p=tb/(name+'.csv');assert not p.exists();write_csv(df,p,index=False)
 # reconciliation with existing tables (M0, M6, M1, M7; frozen)
 rec=[]
 for nm,new,oldf,keys in [('period',period,OLD/'tables/period_metrics.csv',['horizon','period','month','driver','role','scale']),('monthly',month,OLD/'tables/monthly_metrics.csv',['horizon','period','month','driver','role','scale'])]:
  old=pd.read_csv(oldf);old=old[old.scheme=='frozen']
  for m in ['M0','M1','M6','M7']:
   j=new[new.model==m].merge(old[old.model==m],on=keys,suffixes=('_new','_old'),validate='one_to_one')
   for met in ['ic','rank_ic','r2_centered']:
    d=(j[met+'_new']-j[met+'_old']).abs();rec.append(dict(table=nm,model=m,metric=met,cells=len(j),max_abs_diff=float(d.max()),n_over_1e6=int((d>1e-6).sum())))
 write_csv(pd.DataFrame(rec),tb/'reconciliation_vs_existing.csv',index=False)
 # failed-window list and per-net log
 logs=[];leaks=[]
 for m in MONTHS:
  logs+=json.loads((OUT/'checks'/f'{m}_log.json').read_text());leaks+=json.loads((OUT/'checks'/f'{m}_leakage.json').read_text())
 rows=[]
 for r in logs:
  s=r['seeds'];rows.append(dict(month=r['month'],h=r['h'],scale=r['scale'],loss=r['loss'],hidden='-'.join(map(str,r['hidden'])),failed=r['failed'],nonfinite=r['nonfinite'],constant=r['constant'],pred_std_cs=r['pred_std_cs'],pred_std_cp=r['pred_std_cp'],epochs_mean=float(np.mean([x['stage2_epochs'] for x in s])),epochs_min=min(x['stage2_epochs'] for x in s),epochs_max=max(x['stage2_epochs'] for x in s),stage1_nonfinite_seeds=sum(x['stage1_nonfinite'] for x in s),stage1_hit_max_epoch_seeds=sum(x['stage1_epochs_run']>=60 and x['stage1_best_epoch']>=56 for x in s),inner_val_best_mean=float(np.mean([x['stage1_best_val'] for x in s])),seconds=r['seconds']))
 d=pd.DataFrame(rows);write_csv(d,tb/'training_log.csv',index=False);write_csv(d[d.failed],tb/'failed_windows.csv',index=False);write_csv(pd.DataFrame(leaks),tb/'leakage_mlp.csv',index=False)
 # stability
 rows=[];curves=[];keys=['horizon','driver','role','scale','model']
 for key,df in month.groupby(keys):
  for metric in ['ic','rank_ic','delta_ic','delta_r2_centered','vsM6_ic','vsM6_r2_centered']:
   for p,dd in df.groupby('period'):
    dd=dd.sort_values('month').copy();v=dd[metric].to_numpy();valid=(dd.n>=1000).to_numpy()&np.isfinite(v);v=np.where(valid,v,np.nan);idx=np.array([pd.Period(mm,'M').ordinal for mm in dd.month]);ok=np.isfinite(v);n=int(ok.sum());mu=float(np.nanmean(v)) if n else np.nan;sd=float(np.nanstd(v,ddof=1)) if n>=2 else np.nan;within=float(np.mean(abs(v[ok]-mu)<=.05)) if n else np.nan;jumps=np.abs(np.diff(v));jumps=np.where(np.diff(idx)==1,jumps,np.nan);mx=float(np.nanmax(jumps)) if np.isfinite(jumps).any() else np.nan;trend=float(np.polyfit(idx[ok]-idx[ok].min(),v[ok],1)[0]*n) if n>=2 else np.nan
    grade='single' if p=='P1' else (np.nan if n<2 else ('volatile' if sd>.08 or mx>.15 else ('steady' if sd<=.04 and within>=.8 and (not np.isfinite(mx) or mx<=.10) else ('moderate' if sd<=.08 else 'volatile'))))
    rows.append(dict(zip(keys,key),metric=metric,period=p,mean=mu,std=sd,within_tolerance=within,max_adjacent_change=mx,slope_times_months=trend,drift=abs(trend)>.05,grade=grade,n_months=n,pos_months=int((v[ok]>0).sum()),pos_share=float((v[ok]>0).mean()) if n else np.nan))
    for j,(_,row) in enumerate(dd.iterrows()):
     rolling=float(np.mean(v[j-2:j+1])) if j>=2 and idx[j]-idx[j-2]==2 and np.isfinite(v[j-2:j+1]).all() else np.nan
     curves.append(dict(zip(keys,key),metric=metric,period=p,month=row.month,value=row[metric],eligible=bool(valid[j]),rolling_3month=rolling))
 write_csv(pd.DataFrame(rows),tb/'stability_mlp.csv',index=False);write_csv(pd.DataFrame(curves),tb/'monthly_curves_mlp.csv',index=False)
 print('MERGED',len(month),len(period),len(dbin),len(legs),'failed windows',int(d.failed.sum()),flush=True)
if __name__=='__main__':main()
