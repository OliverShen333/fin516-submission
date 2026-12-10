"""Recompute legacy tabulations from saved predictions and path results."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
from common import *

def d(h):
 age=[];pool=[];status=[]
 for K in [5,1]:
  manifest(f'D_saved_K{K}_h{h}',MONTHS,f'K{K}')
  wd=ROOT/f'wf_v4_K{K}'
  P=pd.concat([pd.read_parquet(wd/'tasks'/f'{m}_h{h}_main_preds.parquet') for m in MONTHS],ignore_index=True)
  M=pd.concat([pd.read_csv(wd/'tasks'/f'{m}_h{h}_metrics.csv') for m in MONTHS],ignore_index=True)
  days=sorted(P.day.unique());di=P.day.map({x:i for i,x in enumerate(days)}).to_numpy();nd=len(days)
  rows=[]
  for t in ['Y_cs_norm','Y_cp_norm','Y_diff_norm','Y_cs_bps','Y_cp_bps']:
   if t+'_actual' not in P:continue
   ok=P[t+'_actual'].notna().to_numpy();y=P.loc[ok,t+'_actual'].to_numpy();dd=di[ok]
   layers=[c[len(t)+1:] for c in P if c.startswith(t+'_') and c[len(t)+1:]!='actual' and P[c].notna().any()]
   preds={l:P.loc[ok,f'{t}_{l}'].to_numpy() for l in layers};sse={l:np.bincount(dd,(y-preds[l])**2,nd) for l in layers};den=sse['L0'].sum()
   for l in layers:
    mm=M[(M.target==t)&(M.layer==l)]
    rows.append(dict(rule='main',horizon=h,target=t,layer=l,r2_in_mean=mm.r2_in.mean(),pooled_oos_r2=1-sse[l].sum()/den,mean_monthly_r2=mm.oos_r2.mean(),months_positive=int((mm.oos_r2>0).sum()),ic_in_mean=mm.ic_in.mean() if 'ic_in' in mm else np.nan,ic_pooled=np.corrcoef(preds[l],y)[0,1] if l!='L0' else np.nan,ic_rank_in_mean=mm.ic_rank_in.mean() if 'ic_rank_in' in mm else np.nan,ic_rank_val_mean=mm.ic_rank.mean() if 'ic_rank' in mm else np.nan,n_test=len(y)))
   if t=='Y_diff_norm':continue
   leg='s' if '_cs_' in t else 'p';ag=P[f'tage_{leg}'];zero=P[f'tzero_{leg}'];groups={'tage_0':ag==0,'tage_1_to_5':ag.between(1,5)&~zero,'tage_gt5_before_t':(ag>5)&~zero,'tzero':zero}
   assert (np.column_stack(list(groups.values())).sum(1)==1).all()
   for group,sel in groups.items():
    yy=P.loc[sel,t+'_actual'].to_numpy(float);l0=P.loc[sel,t+'_L0'].to_numpy(float);sst=np.sum((yy-l0)**2)
    for layer in ['FULL1s','B1s']:
     pred=P.loc[sel,f'{t}_{layer}'].to_numpy(float);se=np.sum((yy-pred)**2)
     age.append(dict(variant=f'K{K}',horizon=h,target=t,leg=leg,layer=layer,target_age_group=group,group_priority='tzero > tage_0 > tage_1_to_5_non_tzero > tage_gt5_non_tzero',n=len(yy),sse=se,sst=sst,pooled_oos_r2=1-se/sst if sst else np.nan))
  a=pd.DataFrame(rows);o=pd.read_csv(wd/'summary/pooled_r2.csv');o=o[(o.horizon==h)&(o.rule=='main')]
  keys=['rule','horizon','target','layer'];cols=[c for c in a if c not in keys]
  status.append(compare_frames(a,o,keys,cols,f'D_pooled_K{K}_h{h}'))
  a['variant']=f'K{K}';pool.append(a)
 age=pd.DataFrame(age);old=pd.read_csv(HOME/'results/2026-12-01_missing_data_rule/tables/r2_by_target_age.csv');old=old[old.horizon==h]
 keys=['variant','horizon','target','leg','layer','target_age_group','group_priority']
 status.append(compare_frames(age,old,keys,['n','sse','sst','pooled_oos_r2'],f'D_age_h{h}'))
 write_table(age,f'legacy_D_age_h{h}.csv','legacy');write_table(pd.concat(pool),f'legacy_D_pooled_h{h}.csv','legacy');assert all(status)

def cpart(h):
 mod=module('rrcagg','code/collinearity_v6/aggregate_v6.py');mod.TABLE=OUT/'legacy/C_tables';mod.TABLE.mkdir(exist_ok=True);mod.OUT=ROOT/'wf_v6_collin_K5';mod.part(h)
 new=pd.read_csv(mod.TABLE/f'group_importance_h{h}.csv');old=pd.read_csv(HOME/f'results/2026-12-02_collinearity/tables/group_importance_h{h}.csv')
 keys=['h','target','scale','group'];cols=[c for c in new if c not in keys+['judgement']]
 assert compare_frames(new,old,keys,cols,f'C_group_h{h}')
 write_table(new,f'legacy_C_group_h{h}.csv','legacy')

def baggregate():
 from aggregate import b
 b(True)

if __name__=='__main__':
 mode=sys.argv[1];h=int(sys.argv[2]) if len(sys.argv)>2 else ([1,5] if mode=='D' else [5,60])[int(os.environ.get('SLURM_ARRAY_TASK_ID',0))]
 {'D':d,'C':cpart,'B':lambda _:baggregate()}[mode](h)
