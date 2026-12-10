# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
from common import *
import shutil, types
def a_gate():
 dest=WORK/'legacy_A'
 for p in [dest/'parts',dest/'qc',dest/'tables']:p.mkdir(parents=True,exist_ok=True)
 shutil.copyfile(BASE/'results/2026-12-02_driver_asymmetry/tables/q_cutpoints.csv',dest/'tables/q_cutpoints.csv')
 src=(BASE/'code/driver_v8/analyze.py').read_text().replace("OUT=BASE/'results/2026-12-02_driver_asymmetry'",f'OUT=Path({str(dest)!r})')
 m=types.ModuleType('legacy_A');exec(compile(src,'driver_v8/analyze.py','exec'),m.__dict__)
 allrows=[]
 for h in [1,5]:
  for version in ['A','B']:
   m.part(version,'K5',h)
   n=pd.read_csv(dest/'parts'/f'{version}_K5_h{h}.csv');allrows.append(n)
   refbase=BASE/'results/2026-12-02_driver_asymmetry/tables'
   for kind,file in ([('all','asymmetry_all'),('driver','asymmetry_by_driver'),('period','asymmetry_by_driver_period'),('q_bin','asymmetry_by_q_bin')] if version=='A' else [('driver','asymmetry_refit_by_driver')]):
    old=pd.read_csv(refbase/f'{file}.csv');old=old[(old.horizon==h)&(old.variant=='K5')]
    new=n[n.kind==kind]
    cols=['n','n_days','inc_spot','inc_perp','diff','ratio']+[c+s for c in ['inc_spot','inc_perp','diff'] for s in ['_ci_lo','_ci_hi']]
    compare(new,old,['version','variant','horizon','target_scale','kind','subset'],cols,f'A_{version}_{kind}_h{h}')
 full=pd.concat(allrows,ignore_index=True);csv(full,WORK/'parts/A_legacy.csv','legacy')
 old=pd.read_csv(refbase/'headline.csv');checks=[]
 for _,r in old.iterrows():
  z=full[(full.version==r['version'])&(full.horizon==r['h'])&(full.target_scale==r['scale'])&(full.subset==r['group'])].iloc[0]
  for c in ['inc_spot','inc_perp','diff']:
   checks.append(dict(check='headline_rounded',column=c,abs_diff=abs(float(f'{z[c]:.6f}')-r[c]),passed=float(f'{z[c]:.6f}')==r[c],feature_set='legacy'))
 csv(checks,RESULT/'qc/A_headline.csv');assert all(r['passed'] for r in checks)
 savejson(WORK/'checks/A_legacy_pass.json',dict(passed=True))
def c_gate():
 df=pd.concat([pd.read_parquet(ROOT/'wf_v9_K5S_roll/tasks'/f'{m}_h5_main_preds.parquet') for m in VAL],ignore_index=True)
 out=[];dk=[]
 for p in PERIODS:
  sub=df.loc[pmask(df,p)];rng=np.random.Generator(np.random.PCG64(20261252).jumped(list(PERIODS).index(p)))
  for t in rc.TARGETS:
   for l in ['B1s','FULL1s']:
    a=rc.daily_metrics(sub,t,l);point=rc.metric_values(a.sum(0));bs=rc.metric_values(rc.boot(a,5,rng));row=dict(period=p,horizon=5,target=t,layer=l,n=len(sub))
    for j,n in enumerate(rc.METRICS):row[n]=point[j];row[n+'_ci_lo'],row[n+'_ci_hi']=rc.ci(bs[:,j])
    out.append(row)
  for t in ['Y_cs_norm','Y_cp_norm','Y_diff_norm']:
   y=sub[t+'_actual'].to_numpy();st=rc.squared(y,sub[t+'_L0'].to_numpy())
   for l in ['B1s','FULL1s']:
    se=rc.squared(y,sub[t+'_'+l].to_numpy())
    for k in [0,1,2]:
     w=sub.D.to_numpy()**k;dk.append(dict(period=p,horizon=5,target=t,layer=l,k=k,n=len(sub),r2=1-(w*se).sum()/(w*st).sum()))
 oldbase=BASE/'results/2026-12-02_regime_variation/tables'
 old=pd.read_csv(oldbase/'period_metrics.csv');old=old[(old.horizon==5)&old.layer.isin(['B1s','FULL1s'])]
 compare(pd.DataFrame(out),old,['period','horizon','target','layer'],['n']+[n+s for n in rc.METRICS for s in ['','_ci_lo','_ci_hi']],'C_period_metrics')
 old=pd.read_csv(oldbase/'dk_weighted_r2.csv');old=old[old.horizon==5]
 compare(pd.DataFrame(dk),old,['period','horizon','target','layer','k'],['n','r2'],'C_dk_weighted')
 csv(out,WORK/'parts/C_legacy_period.csv','legacy');csv(dk,WORK/'parts/C_legacy_dk.csv','legacy')
 savejson(WORK/'checks/C_legacy_pass.json',dict(passed=True))
def d_gate():
 rows=[]
 for h in [1,5]:
  data=pd.read_parquet(ROOT/'wf_v9_K5S_loo/tasks'/f'P0_h{h}_main_preds.parquet')
  wf=pd.concat([pred(m,h,'legacy') for m in VAL],ignore_index=True);wf=wf.loc[pmask(wf,'P0')]
  assert set(data.event_id)==set(wf.event_id)
  for t in TARGETS:
   y=data[t+'_actual'].to_numpy();yr=wf[t+'_actual'].to_numpy()
   for l in ['L0','B1s','FULL1s']:
    if l=='B1s':
     # The saved rolling table contains the identical pooled ratio; load the requested column once per month.
     yy=pd.concat([pd.read_parquet(ROOT/'wf_v9_K5S_roll/tasks'/f'{m}_h{h}_main_preds.parquet',columns=['day',t+'_B1s']) for m in VAL],ignore_index=True)
     x=yy.loc[pmask(yy,'P0'),t+'_B1s'].to_numpy()
    else:x=wf[t+'_'+l].to_numpy()
    score=1-rc.squared(y,data[t+'_'+l].to_numpy()).sum()/rc.squared(y,data[t+'_L0'].to_numpy()).sum()
    rolling=1-rc.squared(yr,x).sum()/rc.squared(yr,wf[t+'_L0'].to_numpy()).sum();ratio,label=rc.r4(rolling,score)
    rows.append(dict(period='P0',horizon=h,target=t,layer=l,n=len(data),loo_r2=score,rolling_r2=rolling,ratio=ratio,verdict=label))
 old=pd.read_csv(BASE/'results/2026-12-02_regime_variation/tables/leave_one_period_out.csv');old=old[(old.period=='P0')&old.horizon.isin([1,5])&old.target.isin(TARGETS)]
 compare(pd.DataFrame(rows),old,['period','horizon','target','layer'],['n','loo_r2','rolling_r2','ratio'],'D_leave_P0_out')
 csv(rows,WORK/'parts/D_legacy.csv','legacy');savejson(WORK/'checks/D_legacy_pass.json',dict(passed=True))
def e_run(feature):
 old=BASE/'results/2026-12-03_regime_events';dest=WORK/f'E_{feature}';(dest/'tables').mkdir(parents=True,exist_ok=True)
 shutil.copyfile(old/'events.csv',dest/'events.csv');shutil.copyfile(old/'tables/expected_signs.csv',dest/'tables/expected_signs.csv')
 src=(BASE/'code/events_v12/analyze.py').read_text()
 src=src.replace("OUT=R/'2026-12-03_regime_events'",f'OUT=Path({str(dest)!r})')
 src=src.replace("open(T/'monthly_extra.csv')",f"open({str(old/'tables/monthly_extra.csv')!r})")
 if feature=='final23':
  assert (WORK/'checks/B_final23_pass.json').exists()
  src=src.replace("open(R/'2026-12-02_ic_metrics/tables/monthly_metrics.csv')",f"open({str(WORK/'B_final23/tables/event_monthly_metrics.csv')!r})")
 exec(compile(src,'events_v12/analyze.py','exec'),{'__name__':'rr2_events'})
 src=(BASE/'code/events_v12/analysis2.py').read_text().replace("T=Path('${FIN516_REPO}/results/2026-12-03_regime_events/tables')",f'T=Path({str(dest/"tables")!r})')
 exec(compile(src,'events_v12/analysis2.py','exec'),{'__name__':'rr2_events_clean'})
 if feature=='legacy':
  for p in (dest/'tables').glob('*.csv'):
   if p.name=='expected_signs.csv':continue
   a=pd.read_csv(p);b=pd.read_csv(old/'tables'/p.name);assert list(a.columns)==list(b.columns) and a.shape==b.shape,p
   numeric=[c for c in a if pd.api.types.is_numeric_dtype(a[c])]
   # Positional row key avoids the nonunique event × series source formats.
   a['row']=np.arange(len(a));b['row']=np.arange(len(b))
   compare(a,b,['row'],numeric,'E_'+p.stem)
   for c in set(a.columns)-set(numeric)-{'row'}:assert a[c].fillna('').equals(b[c].fillna('')),(p,c)
  assert len(pd.read_csv(dest/'events.csv'))==51
  savejson(WORK/'checks/E_legacy_pass.json',dict(passed=True,events=51,included=42))
if __name__=='__main__':
 assert os.environ.get('SLURM_JOB_ID');paths=init_audit();t0=time.perf_counter();mode=sys.argv[1]
 if mode=='array':mode=['A','C','D','E'][int(os.environ['SLURM_ARRAY_TASK_ID'])]
 if mode=='A':a_gate()
 elif mode=='C':c_gate()
 elif mode=='D':d_gate()
 elif mode=='E':e_run('legacy')
 elif mode=='Efinal':
  assert (WORK/'checks/E_legacy_pass.json').exists();e_run('final23')
 audited_done(paths,'legacy_gate_'+mode,t0)
