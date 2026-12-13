from common import *
from engine import metrics,bootstrap,fit
from window import FEATURES
from scipy.stats import spearmanr
def merge():
 tb=RESULT/'tables';a=pd.concat([pd.read_csv(OUT/'tasks'/f'{m}_attrib.csv') for m in MONTHS],ignore_index=True);a.to_csv(tb/'rolling_attribution.csv',index=False)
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
 oo=[];oc=[]
 for scale in ['norm','bps']:
  parts=[np.load(OUT/'tasks'/f'{m}_{scale}_oos.npz') for m in MONTHS];draw=sum(z['draws'] for z in parts);den=sum(z['den'] for z in parts);d=draw/den;phi=d.mean(0);se=d.std(0,ddof=1)/np.sqrt(len(d));u=sum(z['u_sse'] for z in parts)/den;sse=sum(z['sse'] for z in parts);empty=sum(z['empty'] for z in parts);r2=1-sse/den;r0=1-empty/den
  global_den=sum(z['sum_y2'] for z in parts)-sum(z['sum_y'] for z in parts)**2/sum(z['n'] for z in parts)
  for t in range(4):
   h=[5,5,1,1][t];target=f'Y_{["cs","cp","cs","cp"][t]}_{scale}'
   for j,f in enumerate(FEATURES):oo.append(dict(h=h,scale=scale,target=target,feature=f,phi_oos=phi[j,t],phi_oos_se=se[j,t],u_oos=u[j,t],r2_oos=r2[t],r2_empty=r0[t],r2_global_baseline=1-sse[t]/global_den[t],sum_phi_error=abs(phi[:,t].sum()-(r2[t]-r0[t])),permutations=5000))
   ins=w[(w.h==h)&(w.target==target)].set_index('feature').loc[FEATURES]
   roll=a[(a.h==h)&(a.target==target)].groupby('feature').phi.mean().loc[FEATURES]
   oc.append(dict(h=h,target=target,scale=scale,spearman_phi=spearmanr(ins.phi,phi[:,t]).statistic,spearman_rolling_mean_phi=spearmanr(roll,phi[:,t]).statistic,same_sign_phi=np.mean(np.sign(ins.phi)==np.sign(phi[:,t])),negative_oos_features=int((phi[:,t]<0).sum()),r2_oos=r2[t],r2_empty=r0[t]))
 pd.DataFrame(oo).to_csv(tb/'pooled_oos_attribution.csv',index=False);pd.DataFrame(oc).to_csv(tb/'oos_consistency.csv',index=False)

if __name__=='__main__':merge()
