"""Frozen lead/bootstrap and monthly panel definitions; numerical execution is Slurm-only."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import os,sys,ast,json
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import rankdata
from legacy import BASE,ROOT,WORK,RESULT,read,eventpath
TARGETS=['Y_cs_norm','Y_cp_norm','Y_cs_bps','Y_cp_bps']
GROUPS=['all','perp_dominant','spot_dominant']
MONTHS=[f'2026-{i:02d}' for i in range(1,12)]
def leadfn():
 ns=dict(np=np,pd=pd,TARGETS=TARGETS,LAYERS=['L0','B1s_own','B1s'])
 src=(BASE/'code/driver_v8/analyze.py').read_text().replace("('diff',bs-bp)","('diff',bs-bp),('ratio',bs/bp)")
 nodes=[n for n in ast.parse(src).body if isinstance(n,ast.FunctionDef) and n.name in ['evaluate','verdict']]
 exec(compile(ast.Module(body=nodes,type_ignores=[]),'frozen_lead_evaluate','exec'),ns)
 return ns['evaluate']
def apred(m,h,g='all',old=False):
 if old:
  folder='wf_v4_K5' if g=='all' else 'wf_v8_'+('perp' if g=='perp_dominant' else 'spot')+'_dom'
  p=ROOT/folder/'tasks'/f'{m}_h{h}_main_preds.parquet'
 elif g=='all':p=ROOT/'wf_v31_oos2026_desc/oos2026/predictions'/f'{m}_h{h}.parquet'
 else:p=WORK/'lead'/g/m/'tasks'/f'{m}_h{h}_main_preds.parquet'
 d=read(p)
 if 'driver' not in d:d=d.merge(read(eventpath(m),columns=['event_id','driver']),on='event_id',validate='one_to_one')
 return d
def A():
 fn=leadfn();rows=[]
 for h in [1,5]:
  for version in ['A','B']:
   for g in GROUPS:
    fitg='all' if version=='A' else g
    d=pd.concat([apred(m,h,fitg) for m in MONTHS],ignore_index=True)
    if g!='all':d=d[d.driver.eq(g)]
    for sample,lo,hi in [('2026','2026-01-01','2026-12-01'),('2026H1','2026-01-01','2026-07-01'),('2026H2','2026-07-01','2026-12-01')]:
     ss=d[(d.day>=lo)&(d.day<hi)];out,_=fn(ss,h,'K5',version,'sample',g)
     for r in out:r.update(sample=sample,feature_set='legacy',canonical_period=sample,small_sample=len(ss)<1000,sample_note='',period_scheme='2026',period=sample,all_B_equals_A=version=='B' and g=='all')
     rows+=out
 cols=list(pd.read_csv(BASE/'results/2026-12-05_rerun23_lead_stability/tables/A_period_r2.csv',nrows=0).columns)+['sample']
 df=pd.DataFrame(rows).reindex(columns=cols);df.to_csv(RESULT/'tables/A_lead_2026.csv',index=False)
 ref=pd.read_csv(BASE/'results/2026-12-06_oos2026_desc/tables/comparison_lead.csv')
 ref=ref[ref['sample'].eq('2026')]
 if ref.empty:
  ref=pd.read_csv(BASE/'results/2026-12-06_oos2026_desc/tables/oos2026/lead.csv');ref=ref[ref['sample'].eq('overall')]
 now=df[df.version.eq('A')&df['sample'].eq('2026')]
 compare(now,ref,['version','horizon','target_scale','subset'],['n','n_days']+[c+s for c in ['inc_spot','inc_perp','diff','ratio'] for s in ['','_ci_lo','_ci_hi']],'A_2026_shared')
def compare(a,b,keys,cols,name,tol=1e-9):
 z=a.merge(b,on=keys,suffixes=('_new','_old'),validate='one_to_one');assert len(z)==len(a)==len(b),(name,len(z),len(a),len(b))
 checks=[]
 for c in cols:
  x=z[c+'_new'].to_numpy(float);y=z[c+'_old'].to_numpy(float);err=float(np.nanmax(abs(x-y),initial=0));checks.append(dict(check=name,column=c,max_abs_error=err,tolerance=tol,passed=bool(np.isclose(x,y,rtol=0,atol=tol,equal_nan=True).all())))
 pd.DataFrame(checks).to_csv(RESULT/'tables'/f'check_{name}.csv',index=False)
 assert all(r['passed'] for r in checks),checks
def Ahistorical(h):
 fn=leadfn();ref=pd.read_csv(BASE/'results/2026-12-05_rerun23_lead_stability/tables/A_period_r2.csv')
 ref=ref[ref.feature_set.eq('legacy')&ref.version.eq('B')&ref.horizon.eq(h)]
 periods={'P0':('2021-01-01','2022-07-08'),'P1':('2022-07-08','2023-03-22'),'P2':('2023-03-22','2026-01-01'),'P2a':('2023-03-22','2024-01-01'),'P2b':('2024-01-01','2025-01-01'),'P2c':('2025-01-01','2026-01-01')}
 rows=[]
 for g in GROUPS:
  d=pd.concat([apred(f'{y}-{m:02d}',h,g,True) for y in range(2021,2026) for m in range(1,13)],ignore_index=True)
  for p,(lo,hi) in periods.items():
   out,_=fn(d[(d.day>=lo)&(d.day<hi)],h,'K5','B','period',g)
   aliases=([('paper5',p)] if p!='P2' else [])+([('legacy3',{'P0':'P1','P1':'P2','P2':'P3'}[p])] if p in ['P0','P1','P2'] else [])
   for scheme,label in aliases:
    rows.extend([dict(r,subset=g,period_scheme=scheme,period=label,feature_set='legacy') for r in out])
 df=pd.DataFrame(rows);df.to_csv(RESULT/'tables'/f'A_B_historical_h{h}.csv',index=False)
 compare(df,ref,['version','horizon','target_scale','subset','period_scheme','period'],['n','n_days']+[c+s for c in ['inc_spot','inc_perp','diff','ratio'] for s in ['','_ci_lo','_ci_hi']],f'A_B_historical_h{h}')
def panelrow(m,p):
 r=dict(month=m,M1_perp_share=float(p.driver.eq('perp_dominant').mean()),M2_D_median=float(p.D.median()))
 for g,short in [('combined','comb'),('spot_dominant','spot'),('perp_dominant','perp')]:
  d=p[p.driver.ne('balanced')] if g=='combined' else p[p.driver.eq(g)]
  spot=d.driver.eq('spot_dominant').to_numpy()
  r['M3_fbp_'+short]=float(np.where(spot,d.Y_cp_bps_actual,d.Y_cs_bps_actual).mean()) if len(d)>=1000 else np.nan
  for role,cs in [('lea',spot),('fol',~spot)]:
   y=np.where(cs,d.Y_cs_bps_actual,d.Y_cp_bps_actual);x=np.where(cs,d.Y_cs_bps_FULL1s,d.Y_cp_bps_FULL1s)
   # Same daily sums as ic_v11, so accumulation order matches its monthly metrics.
   def corr(x,y):
    x=x.astype(float);y=y.astype(float);_,di=np.unique(d.day,return_inverse=True)
    a=np.column_stack([np.bincount(di,weights=v) for v in [np.ones(len(x)),x,y,x*x,y*y,x*y]]).sum(0)
    n,sx,sy,xx,yy,xy=a;return (n*xy-sx*sy)/np.sqrt(max(n*xx-sx*sx,0)*max(n*yy-sy*sy,0))
   r[f'M4_ic_{role}_{short}']=corr(x,y) if len(d)>=1000 else np.nan
   r[f'M5_rankic_{role}_{short}']=corr(rankdata(x),rankdata(y)) if len(d)>=1000 else np.nan
 r['event_ids']=''
 return r
def B(mode='full'):
 ref=pd.read_csv(BASE/'results/2026-12-03_regime_events/tables/monthly_panel.csv');oldrows=[];newrows=[]
 for m in ([f'2025-{i:02d}' for i in range(1,13)] if mode=='full' else ['2025-01']):
  path=ROOT/'wf_v9_K5S_roll/tasks'/f'{m}_h5_main_preds.parquet' if mode=='full' else WORK/'panel/all'/m/'tasks'/f'{m}_h5_main_preds.parquet'
  p=read(path);p=p.drop(columns=['driver','D'],errors='ignore').merge(read(eventpath(m),columns=['event_id','driver','D']),on='event_id',validate='one_to_one')
  r=panelrow(m,p);r['event_ids']=ref.loc[ref.month.eq(m),'event_ids'].iloc[0];oldrows.append(r)
 old=pd.DataFrame(oldrows).reindex(columns=ref.columns);old.to_csv(RESULT/'tables'/f'B_2025_{mode}_recomputed.csv',index=False)
 compare(old,ref[ref.month.isin(old.month)],['month'],[c for c in ref if c not in ['month','event_ids']],f'B_2025_{mode}',5.00001e-7)
 compare(old.round(6),ref[ref.month.isin(old.month)],['month'],[c for c in ref if c not in ['month','event_ids']],f'B_2025_{mode}_stored_precision',1e-12)
 if mode!='full':return
 for m in MONTHS:
  p=read(WORK/'panel/all'/m/'tasks'/f'{m}_h5_main_preds.parquet');p=p.drop(columns=['driver','D'],errors='ignore').merge(read(eventpath(m),columns=['event_id','driver','D']),on='event_id',validate='one_to_one');newrows.append(panelrow(m,p))
 pd.DataFrame(newrows).reindex(columns=ref.columns).to_csv(RESULT/'tables/B_monthly_2026.csv',index=False)
def E():
 rows=[]
 for h in [1,5,10,30,60]:
  d=pd.concat([read(WORK/'horizon/all'/m/'tasks'/f'{m}_h{h}_main_preds.parquet') for m in MONTHS],ignore_index=True)
  for target in TARGETS:
   y=d[target+'_actual'].to_numpy();p=d[target+'_FULL1s'].to_numpy();mu=d[target+'_L0'].to_numpy()
   rows.append(dict(sample='2026',horizon=h,target=target,layer='FULL1s',feature_set='legacy',qualification='K5 hist_ok_h and hist_ok_h1',n=len(d),r2_train=1-np.square(y-p).astype(float).sum()/np.square(y-mu).astype(float).sum(),ic=np.corrcoef(y.astype(float),p.astype(float))[0,1]))
 pd.DataFrame(rows).to_csv(RESULT/'tables/E_horizon_2026.csv',index=False)
if __name__=='__main__':
 assert os.environ.get('SLURM_JOB_ID')
 if sys.argv[1]=='A':A()
 elif sys.argv[1]=='Ahistorical':Ahistorical(int(sys.argv[2]))
 elif sys.argv[1]=='B':B(sys.argv[2] if len(sys.argv)>2 else 'full')
 elif sys.argv[1]=='E':E()
