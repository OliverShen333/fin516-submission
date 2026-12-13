# Resolve all research inputs and outputs through the public configuration.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
"""Aggregate 2020 path + rolling stability -> tables/, core_features.json (rules in LOGIC.md)."""
from common import *
import pickle,glob
T=RESULT/'tables';T.mkdir(exist_ok=True);S=OUT/'sel'
PRIM={}
for c in ['log_D','log_sigma0','sign']:PRIM[c]='DEV'
for c in ['s1_1s','p1_1s']:PRIM[c]='RECENT1S'
for c in ['s2_1s','s3_1s','s4_1s','s5_1s']:PRIM[c]='SPOT_LAGS'
for c in ['p2_1s','p3_1s','p4_1s','p5_1s']:PRIM[c]='PERP_LAGS'
for c in GRP['DRV']:PRIM[c]='DRV'
for c in ['spot_push','perp_push','log_form_s','gap','form_spot_imb','form_perp_imb']:PRIM[c]='FORM_REST'
for c in GRP['STATE']:PRIM[c]='STATE'
for c in GRP['FUND']:PRIM[c]='FUND'
def groups_of(f):return [g for g,cols in GROUPS.items() if f in cols]
TL={'Y_cs_norm':'spot / ÷D','Y_cp_norm':'perp / ÷D','Y_cs_bps':'spot / bp','Y_cp_bps':'perp / bp'}
def prediction_lists(core_reg,core20_reg,tb,tb20):
 # The historical post-registration prediction choice leaves rolling criteria intact.
 if core_reg:
  return core_reg,core20_reg,{}
 if tb:
  return tb,tb20,{}
 if not tb20:
  raise ValueError("No registered, rolling Tier B or 2020-only Tier B prediction features")
 return tb20,tb20,{'candidate_used_for_prediction':
  'tierB_2020only (registered core is empty; see LOGIC.md post-registration note)'}

def main():
 sel=pickle.load(open(S/'sel2020.pkl','rb'));pc=[];cv=[];en=[];gp=[];kept=[]
 for (ver,scale),res in sel.items():
  if ver=='V2clusters':continue
  for (h,target),r in res.items():
   al=r['alphas'];names=r['names'];owners=r['owners']
   for j,n in enumerate(names):
    if n!=owners[j]:continue
    pc.append(pd.DataFrame({'version':ver,'scale':scale,'h':h,'target':target,'feature':n,'group':PRIM.get(n,'?'),'alpha':al,'coef':r['coefs'][j]}))
   cv.append(pd.DataFrame({'version':ver,'scale':scale,'h':h,'target':target,'alpha':al,'cv_mse':r['cv_mean'],'cv_se':r['cv_se'],'val_r2':r['val_r2'],'is_alpha_min':np.arange(len(al))==r['i_min'],'is_alpha_1se':np.arange(len(al))==r['i_1se']}))
   ents=[]
   for o,nzv in r['nz'].items():
    first=int(np.argmax(nzv)) if nzv.any() else -1;ents.append((o,first))
   order=sorted(ents,key=lambda a:(a[1] if a[1]>=0 else 10**6,a[0]))
   for rank,(o,first) in enumerate(order,1):
    j=names.index(o);en.append(dict(version=ver,scale=scale,h=h,target=target,feature=o,group=PRIM.get(o,'?'),entry_alpha=float(al[first]) if first>=0 else np.nan,entry_rank=rank,nonzero_alpha_1se=bool(r['nz'][o][r['i_1se']]),nonzero_alpha_min=bool(r['nz'][o][r['i_min']]),coef_alpha_1se=float(r['coefs'][j,r['i_1se']]),coef_alpha_min=float(r['coefs'][j,r['i_min']]),alpha_1se=float(al[r['i_1se']]),alpha_min=float(al[r['i_min']]),alpha_max=r['alpha_max']))
 pc=pd.concat(pc);cv=pd.concat(cv);en=pd.DataFrame(en)
 write_csv(pc,T/'path_coefficients_2020.csv',index=False);write_csv(cv,T/'cv_curves_2020.csv',index=False);write_csv(en,T/'entry_order_2020.csv',index=False)
 g=pc.assign(a=pc.coef.abs()).groupby(['version','scale','h','target','group','alpha']).a.sum().reset_index().rename(columns={'a':'abs_sum'});write_csv(g,T/'group_path_2020.csv',index=False)
 # kept at alpha_1se vs ablation
 ab=pd.read_csv(PRUNE/'tables/frozen_group_decisions.csv');ab=ab[(ab.horizon==5)].copy();ab['group_pass_target']=(ab.ci_lo>0)&(ab.delta_r2>=0.0005)
 gpass=ab.groupby('group').group_pass_target.sum().ge(3).rename('group_pass');gtab=ab.pivot_table(index='group',columns='target',values='delta_r2').add_prefix('dr2_').join(ab.pivot_table(index='group',columns='target',values='ci_lo').add_prefix('lo_')).join(ab.groupby('group').group_pass_target.sum().rename('targets_passing')).join(gpass)
 m=en[(en.version=='main')&(en.h==5)]
 rows=[]
 for gname,cols in GROUPS.items():
  r=dict(group=gname,n_features=len(cols))
  for t in TARGETS:
   mm=m[(m.target==t)&(m.feature.isin(cols))];r['kept_'+t]=int(mm.nonzero_alpha_1se.sum());r['in_list_'+t]=len(mm)
  rows.append(r)
 gk=pd.DataFrame(rows).set_index('group').join(gtab).reset_index();write_csv(gk,T/'group_kept_vs_ablation.csv',index=False)
 keep_sum=m.groupby('target').nonzero_alpha_1se.sum();write_csv(keep_sum,T/'kept_count_alpha_1se.csv')
 # stability
 wins=sorted(glob.glob(str(S/'win*.pkl')));assert len(wins)==60,len(wins)
 st=[];ev=[];cvw=[]
 for w in wins:
  d=pickle.load(open(w,'rb'));ev.append({'window':Path(w).stem,**d['purge_evidence'],'train_first':d['months'][0],'train_last':d['months'][-1]})
  for key,v in d.items():
   if isinstance(key,tuple):
    scale,h,target=key
    for f in v['features']:st.append(dict(window=Path(w).stem,scale=scale,h=h,target=target,feature=f,kept=f in v['kept'],kept_min=f in v['kept_min'],alpha_1se=v['alpha_1se']))
    cvw.append(dict(window=Path(w).stem,scale=scale,h=h,target=target,alpha_1se=v['alpha_1se'],alpha_min=v['alpha_min'],alpha_max=v['alpha_max'],n_kept=len(v['kept']),n_kept_min=len(v['kept_min'])))
 st=pd.DataFrame(st);ev=pd.DataFrame(ev);cvw=pd.DataFrame(cvw);write_csv(ev,T/'rolling_window_evidence.csv',index=False);write_csv(cvw,T/'rolling_alpha_selected.csv',index=False)
 freq=st.groupby(['scale','h','target','feature']).agg(freq_1se=('kept','mean'),freq_alpha_min=('kept_min','mean'),n_windows=('kept','size')).reset_index();write_csv(freq,T/'rolling_retention_frequency.csv',index=False);write_csv(st,T/'rolling_kept_lists.csv',index=False)
 # core rule
 feats=FULL;rows=[]
 for f in feats:
  if f=='fund_valid' or f in ['same_second_reentry','same_second_reversal','perp_push']:continue
  r=dict(feature=f,groups='|'.join(groups_of(f)))
  nz=0;fr=[];fr1=[];
  for t in TARGETS:
   scale=t.split('_')[-1];x=m[(m.target==t)&(m.feature==f)];z=bool(x.nonzero_alpha_1se.iloc[0]) if len(x) else False;r['nz_'+t]=z;nz+=z
   y=freq[(freq.h==5)&(freq.target==t)&(freq.feature==f)];fv=float(y.freq_1se.iloc[0]) if len(y) else 0.;r['freq_'+t]=fv;fr.append(fv)
  r['n_targets_nonzero']=nz;r['min_freq']=min(fr);r['c1']=nz>=3;r['c2']=min(fr)>=.8;gl=groups_of(f);r['c3']=bool(any(gpass.get(x,False) for x in gl))
  r['core']=r['c1'] and r['c2'] and r['c3'];r['core_2020only']=r['c1'] and r['c3']
  top=0
  for t in TARGETS:
   x=m[(m.target==t)&(m.feature==f)];r['entry_rank_'+t]=int(x.entry_rank.iloc[0]) if len(x) else 999;top+=(r['entry_rank_'+t]<=8) and bool(len(x) and not np.isnan(x.entry_alpha.iloc[0]))
  r['n_targets_top8']=top;r['c1b']=top>=3;r['tierB']=r['c1b'] and r['c2'] and r['c3'];r['tierB_2020only']=r['c1b'] and r['c3'];rows.append(r)
 ct=pd.DataFrame(rows);write_csv(ct,T/'core_criteria.csv',index=False)
 core_reg=[f for f in FULL if f in set(ct[ct.core].feature)];core20_reg=[f for f in FULL if f in set(ct[ct.core_2020only].feature)];tb=[f for f in FULL if f in set(ct[ct.tierB].feature)];tb20=[f for f in FULL if f in set(ct[ct.tierB_2020only].feature)]
 core,core20,note=prediction_lists(core_reg,core20_reg,tb,tb20)
 json.dump({'rule':'see LOGIC.md','registered_core':core_reg,'registered_core_2020only':core20_reg,'tierB':tb,'tierB_2020only':tb20,'fit_lists_source':'registered' if core_reg else 'tierB','core':core,'core_2020only':core20,'fit_lists':{'core':core,'core_2020only':core20},'n_core':len(core),'n_core_2020only':len(core20),'group_pass':{k:bool(v) for k,v in gpass.items()},**note},open(RESULT/'core_features.json','x'),indent=1)
 print('CORE',len(core),core);print('CORE20',len(core20),core20);print(ct[['feature','n_targets_nonzero','min_freq','c1','c2','c3']].to_string());print(gk.to_string())
if __name__=='__main__':main()
