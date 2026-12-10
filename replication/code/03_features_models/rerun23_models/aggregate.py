# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
from common import *
from reproduce import evaluation
from final import finalbase,MODELS
import pickle

def a(k):
 b=finalbase('final23_eval');ev=evaluation(b)
 names=[s[0] for s in MODELS]
 # Preserve the registered metric and paired bootstrap, replacing only model labels.
 evsrc=(HOME/'code/models_v13/evaluate.py').read_text()
 evsrc=evsrc.replace('from common import *','from rrbase import *').replace("models=['M'+str(i) for i in range(8)]+(['H0','H1','H6','H7'] if h==5 else [])",'models='+repr(names)).replace("for scheme in ['frozen','rolling']:","for scheme in ['frozen']:").replace("role,scale,'M0'","role,scale,'O23'")
 exec(compile(evsrc,'final23_metric_reuse','exec'),ev.__dict__)
 oldroles=ev.role_arrays
 def roles(df,role,scale,model=None,scheme='frozen'):
  if role not in ['cs','cp']:return oldroles(df,role,scale,model,scheme)
  suffix='_actual' if model is None else ('_L0' if model=='L0' else f'__{scheme}__{model}')
  return df[f'Y_{role}_{scale}'+suffix].to_numpy(float)
 ev.role_arrays=roles
 periods={**b.PERIODS,'ALL':('2021-01-01','2026-01-01')};h=[1,5][k//24];period=list(periods)[(k%24)//4];driver=['spot_dominant','perp_dominant','combined','all_physical'][k%4];lo,hi=periods[period]
 months=[m for m in MONTHS if m>=lo[:7] and m<=hi[:7]];df=pd.concat([pd.read_parquet(OUT/'final23'/f'A_{m}_h{h}.parquet') for m in months],ignore_index=True);df=df[(df.day.astype(str)>=lo)&(df.day.astype(str)<hi)]
 if driver=='combined':df=df[df.driver.isin(['spot_dominant','perp_dominant'])]
 elif driver!='all_physical':df=df[df.driver==driver]
 oldbase=reuse(False,'legacy_pair_eval');oldbase.OUT=ROOT/'wf_v13_main';dd=pd.concat([pd.read_parquet(oldbase.task_file(m,f'h{h}.parquet')) for m in months],ignore_index=True);dd=dd[(dd.day.astype(str)>=lo)&(dd.day.astype(str)<hi)]
 if driver=='combined':dd=dd[dd.driver.isin(['spot_dominant','perp_dominant'])]
 elif driver!='all_physical':dd=dd[dd.driver==driver]
 rename={f'{target}__frozen__M{i}':f'{target}__frozen__{name}' for target in oldbase.TARGETS for i,name in enumerate(names)};dd=dd.rename(columns=rename);assert df.event_id.to_list()==dd.event_id.to_list();rows=[];deltas=[]
 for role in (['cs','cp'] if driver=='all_physical' else ['leading','following']):
  for scale in ['norm','bps']:
   rows+=ev.evaluate_cell(df,h,period,'ALL',driver,role,scale,7)
   for mi,name in enumerate(names):
    y=roles(df,role,scale);yy=roles(dd,role,scale);assert np.array_equal(y,yy);x=roles(df,role,scale,name);xx=roles(dd,role,scale,name);l0=roles(df,role,scale,'L0');ll=roles(dd,role,scale,'L0');_,aa=oldbase.daily(df,ev.moments(y,x,l0));_,bb=oldbase.daily(dd,ev.moments(yy,xx,ll));pt=ev.metrics(aa.sum(0))-ev.metrics(bb.sum(0));bs=[]
    for packed in oldbase.bootstrap(np.column_stack([aa,bb]),h,7):bs.append(ev.metrics(packed[:,:19])-ev.metrics(packed[:,19:]))
    ci=np.nanquantile(np.concatenate(bs),[.025,.975],axis=0);rec=dict(feature_set='final23',counterpart_feature_set='legacy',horizon=h,period=period,month='ALL',driver=driver,role=role,scale=scale,model=name,model_key=mi,n=len(df),reps=9999,block_days=7,seed=20261203+10*h)
    for j,metric in enumerate(ev.METRICS):rec.update({'delta_'+metric:pt[j],'delta_'+metric+'_lo':ci[0,j],'delta_'+metric+'_hi':ci[1,j]})
    deltas.append(rec)
 frame=pd.DataFrame(rows);frame.insert(0,'feature_set','final23')
 if driver=='all_physical':
  lr=[]
  for role in ['cs','cp']:
   for scale in ['norm','bps']:lr+=ev.evaluate_cell(dd,h,period,'ALL',driver,role,scale,7)
  ld=pd.DataFrame(lr);ld['model']=ld.model.map({n:f'M{i}' for i,n in enumerate(names)});ld.insert(0,'feature_set','legacy');frame=pd.concat([frame,ld],ignore_index=True)
 frame.to_csv(OUT/'eval'/f'A_{k}.csv',index=False)
 pd.DataFrame(deltas).to_csv(OUT/'eval'/f'A_feature_delta_{k}.csv',index=False)

def b(legacy=False):
 base=reuse(False,'legacy_Baggregate') if legacy else finalbase('final23_Baggregate');S=OUT/('legacy/B/sel' if legacy else 'final23/B/sel');sel=pickle.load(open(S/'sel2020.pkl','rb'));pc=[];cv=[];en=[];rolling=[];ev=[];selected=[]
 for (ver,scale),res in sel.items():
  if ver=='V2clusters':continue
  for (h,target),r in res.items():
   al=r['alphas'];names=r['names'];owners=r['owners']
   for j,n in enumerate(names):
    if n==owners[j]:pc.append(pd.DataFrame(dict(version=ver,scale=scale,h=h,target=target,feature=n,alpha=al,coef=r['coefs'][j])))
   cv.append(pd.DataFrame(dict(version=ver,scale=scale,h=h,target=target,alpha=al,cv_mse=r['cv_mean'],cv_se=r['cv_se'],val_r2=r['val_r2'],is_alpha_min=np.arange(len(al))==r['i_min'],is_alpha_1se=np.arange(len(al))==r['i_1se'])))
   ents=[(o,int(np.argmax(v)) if v.any() else -1) for o,v in r['nz'].items()]
   for rank,(o,first) in enumerate(sorted(ents,key=lambda x:(x[1] if x[1]>=0 else 10**6,x[0])),1):
    j=names.index(o);en.append(dict(version=ver,scale=scale,h=h,target=target,feature=o,entry_alpha=float(al[first]) if first>=0 else np.nan,entry_rank=rank,nonzero_alpha_1se=bool(r['nz'][o][r['i_1se']]),nonzero_alpha_min=bool(r['nz'][o][r['i_min']]),coef_alpha_1se=float(r['coefs'][j,r['i_1se']]),coef_alpha_min=float(r['coefs'][j,r['i_min']]),alpha_1se=float(al[r['i_1se']]),alpha_min=float(al[r['i_min']]),alpha_max=r['alpha_max']))
 for k in range(60):
  d=pickle.load(open(S/f'win{k:02d}.pkl','rb'));ev.append(dict(window=f'win{k:02d}',**d['purge_evidence'],train_first=d['months'][0],train_last=d['months'][-1]))
  for key,v in d.items():
   if isinstance(key,tuple):
    scale,h,target=key
    selected.append(dict(window=f'win{k:02d}',scale=scale,h=h,target=target,alpha_1se=v['alpha_1se'],alpha_min=v['alpha_min'],alpha_max=v['alpha_max'],n_kept=len(v['kept']),n_kept_min=len(v['kept_min'])))
    for f in v['features']:rolling.append(dict(window=f'win{k:02d}',scale=scale,h=h,target=target,feature=f,kept=f in v['kept'],kept_min=f in v['kept_min'],alpha_1se=v['alpha_1se']))
 pc=pd.concat(pc);cv=pd.concat(cv);en=pd.DataFrame(en);st=pd.DataFrame(rolling);freq=st.groupby(['scale','h','target','feature']).agg(freq_1se=('kept','mean'),freq_alpha_min=('kept_min','mean'),n_windows=('kept','size')).reset_index()
 primary={f:g for g,cols in base.GROUPS.items() for f in cols}
 for frame in [pc,en]:frame['group']=frame.feature.map(primary)
 ab=pd.read_csv(HOME/'results/2026-12-03_models_pruning/tables/frozen_group_decisions.csv' if legacy else RESULT/'tables/frozen_group_decisions.csv');ab=ab[ab.horizon==5].copy();ab['group_pass_target']=(ab.ci_lo>0)&(ab.delta_r2>=.0005);gpass=ab.groupby('group').group_pass_target.sum().ge(3);m=en[(en.version=='main')&(en.h==5)];rows=[]
 for f in base.FULL:
  if legacy and f in ['fund_valid','same_second_reentry','same_second_reversal','perp_push']:continue
  r=dict(feature=f,groups='|'.join(g for g,c in base.GROUPS.items() if f in c));nz=0;fr=[]
  for target in base.TARGETS:
   x=m[(m.target==target)&(m.feature==f)];z=bool(x.nonzero_alpha_1se.iloc[0]) if len(x) else False;r['nz_'+target]=z;nz+=z
   ff=freq[(freq.h==5)&(freq.target==target)&(freq.feature==f)];value=float(ff.freq_1se.iloc[0]) if len(ff) else 0.;fr.append(value);r['freq_'+target]=value
  r.update(n_targets_nonzero=nz,min_freq=min(fr),c1=nz>=3,c2=min(fr)>=.8,c3=any(gpass.get(g,False) for g,c in base.GROUPS.items() if f in c));r['core']=r['c1'] and r['c2'] and r['c3'];r['core_2020only']=r['c1'] and r['c3'];rows.append(r)
 criteria=pd.DataFrame(rows);obj=dict(registered_core=criteria.loc[criteria.core,'feature'].to_list(),registered_core_2020only=criteria.loc[criteria.core_2020only,'feature'].to_list(),posthoc_five_feature_list='not recomputed',rolling_uses_2021plus=True)
 (RESULT/('legacy_core_features.json' if legacy else 'core_features.json')).write_text(json.dumps(obj,indent=1,ensure_ascii=False))
 tables=[(pc,'path_coefficients_2020'),(cv,'cv_curves_2020'),(en,'entry_order_2020'),(st,'rolling_kept_lists'),(freq,'rolling_retention_frequency'),(criteria,'core_criteria'),(pd.DataFrame(ev),'rolling_window_evidence'),(pd.DataFrame(selected),'rolling_alpha_selected')]
 tables.append((pc.assign(a=pc.coef.abs()).groupby(['version','scale','h','target','group','alpha']).a.sum().reset_index().rename(columns={'a':'abs_sum'}),'group_path_2020'))
 for df,name in tables:write_table(df,('legacy_B_' if legacy else 'B_')+name+'.csv','legacy' if legacy else 'final23')
 if legacy:
  specs=[(pc,'path_coefficients_2020',['version','scale','h','target','feature','group','alpha']),(cv,'cv_curves_2020',['version','scale','h','target','alpha']),(en,'entry_order_2020',['version','scale','h','target','feature','group']),(freq,'rolling_retention_frequency',['scale','h','target','feature']),(criteria,'core_criteria',['feature','groups'])]
  for df,name,keys in specs:
   old=pd.read_csv(HOME/'results/2026-12-04_lasso_path/tables'/(name+'.csv'))
   if 'alpha' in keys:
    keys=[c for c in keys if c!='alpha'];df=df.copy();old=old.copy();df['alpha_index']=df.groupby(keys,sort=False).cumcount();old['alpha_index']=old.groupby(keys,sort=False).cumcount();keys=keys+['alpha_index']
   cols=[c for c in df if c not in keys and pd.api.types.is_numeric_dtype(df[c])];assert compare_frames(df,old,keys,cols,'B_table_'+name)

def c(protocol,h):
 mod=module('rrcagg','code/collinearity_v6/aggregate_v6.py');rows=[];pooled=[]
 P=pd.concat([pd.read_parquet(OUT/'final23'/f'C_{protocol}_{m}_h{h}.parquet') for m in MONTHS],ignore_index=True)
 days=sorted(P.day.unique());di=P.day.map({x:i for i,x in enumerate(days)}).to_numpy();nd=len(days);rng=np.random.default_rng(20261201+h*10);L=7;st=rng.integers(0,nd-L+1,(9999,(nd+L-1)//L));idx=(st[:,:,None]+np.arange(L)).reshape(9999,-1)[:,:nd]
 for target in mod.TARGETS:
  y=P[target+'_actual'].to_numpy();layers=[c[len(target)+1:] for c in P if c.startswith(target+'_') and c[len(target)+1:]!='actual'];sse={l:np.bincount(di,(y-P[target+'_'+l].to_numpy())**2,nd) for l in layers};den=sse['L0'].sum();bootden=sse['L0'][idx].sum(1)
  for layer in layers:pooled.append(dict(h=h,target=target,scale=target.split('_')[-1],layer=layer,pooled_oos_r2=1-sse[layer].sum()/den,n_test=len(y),r2_centered=1-sse[layer].sum()/np.sum((y-y.mean())**2)))
  def gain(a,b):
   diff=sse[a]-sse[b];lo,hi=np.quantile(diff[idx].sum(1)/bootden,[.025,.975]);return 100*diff.sum()/den,100*lo,100*hi
  for g in mod.GROUPS:
   if 'DROP_'+g not in sse:continue
   dr,lo,hi=gain('DROP_'+g,'FULL1s');ar,al,au=gain('B1s','ADD_'+g) if g!='RECENT1S' else [np.nan]*3
   rows.append(dict(protocol=protocol,h=h,target=target,scale=target.split('_')[-1],group=g,drop_dR2_pp=dr,drop_ci_lo_pp=lo,drop_ci_hi_pp=hi,add_to_B1s_dR2_pp=ar,add_ci_lo_pp=al,add_ci_hi_pp=au,judgement='This group contributes independently' if dr>=.10 and lo>0 else 'Other features cover the information in this group'))
 write_table(pd.DataFrame(rows),f'C_{protocol}_group_h{h}.csv','final23');write_table(pd.DataFrame(pooled).assign(protocol=protocol),f'C_{protocol}_pooled_h{h}.csv','final23')
 # Original training-only matrix aggregation, with explicit median VIF.
 vif=[];condition=[];pairs=[]
 for scale in ['norm','bps']:
  arrays=[];allnames=set()
  for tm in MONTHS:
   p=OUT/'final23/C'/protocol/'diagnostics'/f'{tm}_h{h}_{scale}';a=np.load(str(p)+'.npz');meta=json.loads(p.with_suffix('.json').read_text());names=list(a['names']);arrays.append((names,a['corr']));allnames.update(names)
   for name,v in zip(names,a['vif']):vif.append(dict(protocol=protocol,h=h,scale=scale,month=tm,feature=name,vif=v))
   condition.append(dict(protocol=protocol,h=h,scale=scale,month=tm,**{c:meta[c] for c in ['condition_before','condition_without_constants','condition_after','n_columns','n_retained','n_train']},vif_median=float(np.nanmedian(a['vif']))))
  names=sorted(allnames);lookup={f:i for i,f in enumerate(names)};aligned=np.full((len(arrays),len(names),len(names)),np.nan)
  for k,(ns,corr) in enumerate(arrays):
   ids=[lookup[f] for f in ns];aligned[k][np.ix_(ids,ids)]=corr
  matrix=np.nanmedian(aligned,0);df=pd.DataFrame(matrix,columns=names);df.insert(0,'feature',names);df.insert(0,'scale',scale);write_table(df,f'C_{protocol}_corr_h{h}_{scale}.csv','final23')
  for i,f in enumerate(names):
   for j in range(i+1,len(names)):pairs.append(dict(protocol=protocol,h=h,scale=scale,feature1=f,feature2=names[j],corr_median=matrix[i,j],high_abs_ge07=bool(abs(matrix[i,j])>=.7)))
 vv=pd.DataFrame(vif);summary=vv.groupby(['protocol','h','scale','feature']).vif.agg(vif_median='median',vif_max='max',n_windows='size').reset_index()
 for df,name in [(vv,'vif_windows'),(summary,'vif_by_feature'),(pd.DataFrame(condition),'condition_numbers'),(pd.DataFrame(pairs),'corr_pairs')]:write_table(df,f'C_{protocol}_{name}_h{h}.csv','final23')

def d(h):
 base=finalbase('final23_Daggregate');ev=evaluation(base);rows=[];ages=[];composition=[]
 for K in [5,1]:
  rule='K5S' if K==5 else 'K1';prefix='A' if K==5 else 'D_K1';P=pd.concat([pd.read_parquet(OUT/'final23'/f'{prefix}_{m}_h{h}.parquet') for m in MONTHS],ignore_index=True)
  for driver,n in P.driver.value_counts().items():composition.append(dict(rule=rule,horizon=h,driver=driver,n=n,share=n/len(P),protocol='final23_past_only'))
  for target in base.TARGETS:
   y=P[target+'_actual'].to_numpy();x=P[target+'__frozen__O23'].to_numpy();l0=P[target+'_L0'].to_numpy();_,da=base.daily(P,ev.moments(y,x,l0));point=ev.metrics(da.sum(0))
   rng=np.random.default_rng(20261201+10*h);nd=len(da);block=min(7,nd);nb=(nd+block-1)//block;boot=[]
   for first in range(0,9999,128):
    starts=rng.integers(0,nd-block+1,size=(min(128,9999-first),nb));ix=(starts[:,:,None]+np.arange(block)).reshape(len(starts),-1)[:,:nd];boot.append(ev.metrics(da[ix].sum(1)))
   bs=np.concatenate(boot);ci=np.nanquantile(bs,[.025,.975],axis=0)
   row=dict(rule=rule,horizon=h,target=target,scale=target.split('_')[-1],n=len(P),protocol='final23_past_only',model='O23')
   for j,m in enumerate(ev.METRICS):row.update({m:point[j],m+'_lo':ci[0,j],m+'_hi':ci[1,j]})
   rows.append(row);leg='s' if '_cs_' in target else 'p';age=P[f'tage_{leg}'];zero=P[f'tzero_{leg}'];groups={'tage_0':(age==0)&~zero,'tage_1_to_5':age.between(1,5)&~zero,'tage_gt5_before_t':(age>5)&~zero,'tzero':zero};assert (np.column_stack(list(groups.values())).sum(1)==1).all()
   for group,sel in groups.items():
    yy=y[sel];xx=x[sel];ll=l0[sel];ss=np.sum((yy-xx)**2);st=np.sum((yy-ll)**2);ages.append(dict(rule=rule,horizon=h,target=target,leg=leg,layer='O23',target_age_group=group,group_priority='tzero > tage_0 > tage_1_to_5_non_tzero > tage_gt5_non_tzero',n=len(yy),sse=ss,sst=st,pooled_oos_r2=1-ss/st if st else np.nan,r2_centered=1-ss/np.sum((yy-yy.mean())**2) if len(yy) and np.var(yy)>0 else np.nan,ic=np.corrcoef(xx,yy)[0,1] if len(yy)>1 else np.nan,protocol='final23_past_only'))
 for df,name in [(pd.DataFrame(rows),'pooled'),(pd.DataFrame(ages),'age'),(pd.DataFrame(composition),'composition')]:write_table(df,f'D_{name}_h{h}.csv','final23')

if __name__=='__main__':
 mode=sys.argv[1]
 if mode=='A':a(int(sys.argv[2]) if len(sys.argv)>2 else int(os.environ['SLURM_ARRAY_TASK_ID']))
 elif mode=='B':b()
 elif mode=='legacyB':b(True)
 elif mode=='C':c(sys.argv[2],int(sys.argv[3]))
 elif mode=='D':d(int(sys.argv[2]))
