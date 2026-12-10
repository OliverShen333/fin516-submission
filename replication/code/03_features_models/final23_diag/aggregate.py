# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
from common import *
from engine import metrics,bootstrap,fit
from window import FEATURES
from scipy.stats import spearmanr

def period_for(month):
 # Windows assigned by validation month start, including boundary months intact.
 day=month+'-01'
 return next(p for p,(lo,hi) in PERIODS.items() if lo<=day<hi)

def period_job(k):
 scale=['norm','bps'][k%2];period=list(PERIODS)[k//2];months=[m for m in MONTHS if period_for(m)==period];parts=[]
 for m in months:
  # These files are produced by window.py in this run; pandas string dates
  # were serialized as object arrays in the original production artifacts.
  with np.load(OUT/'tasks'/f'{m}_{scale}.npz',allow_pickle=True) as z:parts.append({n:z[n] for n in ['G','B','C','days','owners']})
 days=np.unique(np.concatenate([p['days'] for p in parts]));g=[];b=[];c=[]
 for d in days:
  g.append(sum(p['G'][p['days']==d].sum(0) for p in parts));b.append(sum(p['B'][p['days']==d].sum(0) for p in parts));c.append(sum(p['C'][p['days']==d].sum(0) for p in parts))
 G=np.array(g);B=np.array(b);C=np.array(c);owners=parts[0]['owners'];ci=bootstrap(G,B,C,owners,FEATURES,block=7);r,u,red,be=metrics(G.sum(0),B.sum(0),C.sum(0),owners,FEATURES);rows=[]
 for j,f in enumerate(FEATURES):
  for t in range(4):rows.append(dict(period=period,scale=scale,h=[5,5,1,1][t],target=f'Y_{["cs","cp","cs","cp"][t]}_{scale}',feature=f,u=u[j,t],u_lo=ci[0,j,t],u_hi=ci[1,j,t],redundancy=red[j],r2=r[t],windows=len(months),observed_days=len(days),n_weighted=G[:,0,0].sum(),bootstrap=9999))
 path=OUT/'tasks'/f'period_{period}_{scale}.csv';assert not path.exists();pd.DataFrame(rows).to_csv(path,index=False)
 print('PERIOD_DONE',period,scale,flush=True)

def merge():
 tb=RESULT/'tables';a=pd.concat([pd.read_csv(OUT/'tasks'/f'{m}_attrib_ci.csv') for m in MONTHS],ignore_index=True);a.to_csv(tb/'rolling_attribution.csv',index=False)
 w=a[a.window=='2021-01'].copy();w['window']='W2020';w.to_csv(tb/'w2020_attribution.csv',index=False)
 s=[]
 for key,g in a.groupby(['h','target','scale','feature']):
  h,target,scale,f=key;b0=float(w[(w.h==h)&(w.target==target)&(w.feature==f)].beta.iloc[0]);same=(np.sign(g.beta)==np.sign(b0)).mean()
  s.append(dict(h=h,target=target,scale=scale,feature=f,sign_stability=same,beta_min=g.beta.min(),beta_p05=g.beta.quantile(.05),beta_p25=g.beta.quantile(.25),beta_median=g.beta.median(),beta_p75=g.beta.quantile(.75),beta_p95=g.beta.quantile(.95),beta_max=g.beta.max(),u_min=g.u.min(),u_median=g.u.median(),u_max=g.u.max(),phi_min=g.phi.min(),phi_median=g.phi.median(),phi_max=g.phi.max(),r_min=g.redundancy.min(),r_median=g.redundancy.median(),r_max=g.redundancy.max()))
 s=pd.DataFrame(s);s.to_csv(tb/'feature_stability.csv',index=False);w=w.merge(s,on=['h','target','scale','feature']);w.to_csv(tb/'w2020_summary.csv',index=False)
 roles=[]
 for f,g in w[w.h==5].groupby('feature'):
  core=(g.u_lo>0)&(g.u>=.0005)&(g.sign_stability>=.9);cluster=(g.phi>=.02*g.r2)&(g.redundancy>=.8)
  role='core feature' if core.sum()>=3 else ('correlated-cluster member' if cluster.sum()>=3 else 'negligible')
  roles.append(dict(feature=f,role=role,core_targets=int(core.sum()),cluster_targets=int(cluster.sum()),core_pass_targets=';'.join(g.loc[core,'target']),cluster_pass_targets=';'.join(g.loc[cluster,'target']),basis='h5; core: u_lo>0,u>=0.0005,sign>=0.90 in >=3/4; cluster: phi>=.02*R2,r>=.8 in >=3/4',phi_min=g.phi.min(),phi_max=g.phi.max(),u_min=g.u.min(),u_max=g.u.max(),r_min=g.redundancy.min(),r_max=g.redundancy.max(),sign_min=g.sign_stability.min(),sign_max=g.sign_stability.max()))
 roles=pd.DataFrame(roles);roles.to_csv(RESULT/'feature_roles.csv',index=False);roles.to_csv(tb/'feature_roles.csv',index=False)
 periods=pd.concat([pd.read_csv(OUT/'tasks'/f'period_{p}_{sc}.csv') for p in PERIODS for sc in ['norm','bps']],ignore_index=True);periods.to_csv(tb/'period_independent_contribution.csv',index=False)
 corrrows=[];clusters=[]
 for sc in ['norm','bps']:
  z=np.load(OUT/'tasks'/f'2021-01_{sc}.npz');G=z['G'].sum(0);H=G[1:,1:]-np.outer(G[1:,0],G[0,1:])/G[0,0];ix=[list(z['names'][1:]).index(f) for f in FEATURES];H=H[np.ix_(ix,ix)];corr=H/np.sqrt(np.outer(np.diag(H),np.diag(H)));seen=set();cid=0
  for j,f in enumerate(FEATURES):
   for k,g in enumerate(FEATURES):corrrows.append(dict(scale=sc,feature1=f,feature2=g,rho=corr[j,k]))
   if j in seen:continue
   todo=[j];members=[]
   while todo:
    i=todo.pop()
    if i in seen:continue
    seen.add(i);members.append(i);todo+=list(np.where(abs(corr[i])>.8)[0])
   cid+=1
   for i in members:clusters.append(dict(scale=sc,cluster=cid,feature=FEATURES[i],size=len(members),members=';'.join(FEATURES[x] for x in members)))
 pd.DataFrame(corrrows).to_csv(tb/'correlation_w2020.csv',index=False);pd.DataFrame(clusters).to_csv(tb/'correlation_clusters.csv',index=False)
 checks=pd.concat([pd.read_csv(OUT/'checks'/f'{m}_numerical.csv') for m in MONTHS],ignore_index=True);checks.to_csv(tb/'numerical_checks.csv',index=False)
 pd.concat([pd.read_csv(OUT/'tasks'/f'{m}_coef.csv') for m in MONTHS]).to_csv(tb/'all_coefficients.csv',index=False)
 exact=json.loads((OUT/'checks/2021-01_exact.json').read_text());pd.DataFrame(exact).to_csv(tb/'exact_shapley_check.csv',index=False)
 oo=[];oc=[]
 for scale in ['norm','bps']:
  parts=[np.load(OUT/'tasks'/f'{m}_{scale}_oos20k.npz') for m in MONTHS];draw=sum(z['draws'] for z in parts);den=sum(z['den'] for z in parts);d=draw/den;phi=d.mean(0);se=d.std(0,ddof=1)/np.sqrt(len(d));u=sum(z['u_sse'] for z in parts)/den;sse=sum(z['sse'] for z in parts);empty=sum(z['empty'] for z in parts);r2=1-sse/den;r0=1-empty/den
  global_den=sum(z['sum_y2'] for z in parts)-sum(z['sum_y'] for z in parts)**2/sum(z['n'] for z in parts)
  for t in range(4):
   h=[5,5,1,1][t];target=f'Y_{["cs","cp","cs","cp"][t]}_{scale}'
   for j,f in enumerate(FEATURES):oo.append(dict(h=h,scale=scale,target=target,feature=f,phi_oos=phi[j,t],phi_oos_se=se[j,t],u_oos=u[j,t],r2_oos=r2[t],r2_empty=r0[t],r2_global_baseline=1-sse[t]/global_den[t],sum_phi_error=abs(phi[:,t].sum()-(r2[t]-r0[t])),permutations=20000))
   ins=w[(w.h==h)&(w.target==target)].set_index('feature').loc[FEATURES]
   roll=a[(a.h==h)&(a.target==target)].groupby('feature').phi.mean().loc[FEATURES]
   oc.append(dict(h=h,target=target,scale=scale,spearman_phi=spearmanr(ins.phi,phi[:,t]).statistic,spearman_rolling_mean_phi=spearmanr(roll,phi[:,t]).statistic,same_sign_phi=np.mean(np.sign(ins.phi)==np.sign(phi[:,t])),negative_oos_features=int((phi[:,t]<0).sum()),r2_oos=r2[t],r2_empty=r0[t]))
 pd.DataFrame(oo).to_csv(tb/'pooled_oos_attribution.csv',index=False);pd.DataFrame(oc).to_csv(tb/'oos_consistency.csv',index=False)
 # M0 comparison with identical driver/physical-leg slicing is done separately below.
 # M0 uses different feature set; comparison handled via legacy roles.
 # m0_reconcile(tb)
 acceptance=[dict(check='Gram vs direct OLS',value=checks.gram_ols_error.max(),threshold=1e-10,passed=checks.gram_ols_error.max()<1e-10),dict(check='u vs direct dropped OLS',value=checks.u_refit_error.max(),threshold=1e-10,passed=checks.u_refit_error.max()<1e-10),dict(check='sum phi vs full R2',value=checks.sum_phi_error.max(),threshold=1e-8,passed=checks.sum_phi_error.max()<1e-8),dict(check='minimum purge seconds',value=checks.purge_s.min(),threshold=3600,passed=checks.purge_s.min()>=3600),dict(check='exact 10-feature Shapley',value=max(r['max_abs_error']/r['tolerance'] for r in exact),threshold=1,passed=all(r['pass'] for r in exact)),dict(check='OOS sum phi vs full minus empty',value=pd.DataFrame(oo).sum_phi_error.max(),threshold=1e-8,passed=pd.DataFrame(oo).sum_phi_error.max()<1e-8)]
 pd.DataFrame(acceptance).to_csv(tb/'acceptance_checks.csv',index=False)
 summary=[dict(core=int((roles.role=='core feature').sum()),cluster=int((roles.role=='correlated-cluster member').sum()),negligible=int((roles.role=='negligible').sum()),features=len(FEATURES),windows=60)]
 pd.DataFrame(summary).to_csv(tb/'headline.csv',index=False)
 print('MERGE',acceptance,roles[['feature','role']].to_string(index=False),flush=True)

def m0_reconcile(tb):
 """Use saved validation Gram and direct M0 prediction tables, no raw data needed."""
 old=pd.read_csv(HOME/'results/2026-12-03_models_pruning/tables/period_metrics.csv');print('M0_COLUMNS',list(old),flush=True)
 # All-event physical-leg reconstruction is comparable to paired lead/follow mixtures,
 # whereas published period rows condition on driver/role and use period-own means.
 # Save published rows and an explicit scope map, then calculate exact all-event M0 reference.
 old=old[(old.model=='M0')&(old.scheme=='frozen')];old.to_csv(tb/'m0_published_reference.csv',index=False)
 scopes=pd.concat([pd.read_csv(OUT/'tasks'/f'{m}_m0_scopes.csv') for m in MONTHS]);scopes=scopes.groupby(['h','scale','period','driver','role'])[['n','sy','yy','sse']].sum().reset_index();scopes['new_r2']=1-scopes.sse/(scopes.yy-scopes.sy**2/scopes.n)
 scopes=scopes.merge(old.rename(columns={'horizon':'h','n':'m0_n','r2_centered':'m0_r2'})[['h','scale','period','driver','role','m0_n','m0_r2']],on=['h','scale','period','driver','role'],validate='one_to_one');scopes['r2_difference']=scopes.new_r2-scopes.m0_r2;scopes['same_n']=scopes.n==scopes.m0_n;scopes.to_csv(tb/'m0_period_table_reconciliation.csv',index=False)
 pd.DataFrame([dict(max_abs_r2_difference=scopes.r2_difference.abs().max(),cells=len(scopes),same_n_cells=int(scopes.same_n.sum()))]).to_csv(tb/'m0_reconciliation_summary.csv',index=False)
 import importlib.util
 sp=importlib.util.spec_from_file_location('v13common',HOME/'code/models_v13/common.py');legacy=importlib.util.module_from_spec(sp);sp.loader.exec_module(legacy)
 rows=[]
 for h in [5,1]:
  for scale in ['norm','bps']:
   sy=np.zeros(2);yy=np.zeros(2);ss=np.zeros(2);n=0.;monthlyden=np.zeros(2);newss=np.zeros(2)
   for m in MONTHS:
    cols=[f'Y_{l}_{scale}_{s}' for l in ['cs','cp'] for s in ['actual']]+[f'Y_{l}_{scale}__frozen__M0' for l in ['cs','cp']]
    frame=pd.read_parquet(legacy.task_file(m,f'h{h}.parquet'),columns=cols)
    for t,l in enumerate(['cs','cp']):
     y=frame[f'Y_{l}_{scale}_actual'].to_numpy();p=frame[f'Y_{l}_{scale}__frozen__M0'].to_numpy();sy[t]+=y.sum();yy[t]+=y@y;ss[t]+=np.sum((y-p)**2);monthlyden[t]+=np.sum((y-y.mean())**2)
    n+=len(frame)
    z=np.load(OUT/'tasks'/f'{m}_{scale}_oos.npz');newss+=z['sse'][[0,1] if h==5 else [2,3]]
   for t,l in enumerate(['cs','cp']):rows.append(dict(h=h,scale=scale,target=f'Y_{l}_{scale}',n=n,m0_r2_month_baseline=1-ss[t]/monthlyden[t],new_r2_month_baseline=1-newss[t]/monthlyden[t],difference_month=(ss[t]-newss[t])/monthlyden[t],m0_r2_global_baseline=1-ss[t]/(yy[t]-sy[t]**2/n),new_r2_global_baseline=1-newss[t]/(yy[t]-sy[t]**2/n),note='All K5S physical legs; publication rows driver/lead-follower sliced; new drops only duplicate and constant'))
 pd.DataFrame(rows).to_csv(tb/'m0_reconciliation.csv',index=False)

if __name__=='__main__':
 if sys.argv[1]=='period':period_job(int(os.environ.get('SLURM_ARRAY_TASK_ID',sys.argv[2] if len(sys.argv)>2 else 0)))
 elif sys.argv[1]=='merge':
  marker=OUT/'checks/ols_merge_done.json'
  if marker.exists():print('SKIP_COMPLETE_OLS_MERGE',flush=True)
  else:merge();write_json(marker,dict(completed=True))
