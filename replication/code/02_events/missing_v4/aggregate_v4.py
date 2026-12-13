"""Parallel aggregation of walk-forward event results. Modes:
  part  RULE HORIZON : reads predictions of all task directories listed in WF_DIRS (comma separated, columns merged by event_id), writes summary/parts/<rule>_h<h>_*.csv
  merge              : concatenates the parts into summary files (pooled_r2.csv, increments.csv, yearly_validation.csv, quintiles.csv, ...)
Array mapping for 'part' without arguments: SLURM_ARRAY_TASK_ID 0..9 -> (rule,horizon)."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
_fin_sys.path.insert(0, str(_fin_package.parent))
from replication.code.driver_v8.atomic import atomic_csv, atomic_parquet
import os,sys,json,numpy as np,pandas as pd
sys.path.insert(0,_fin_config.resolve('legacy', 'scripts'))
from signal_io import ROOT,DEV_MONTHS
DIRS=os.environ.get('WF_DIRS','wf_v4_K5').split(',');SUMM=ROOT/os.environ.get('WF_SUMMARY','wf_v4_K5')/'summary';PARTS=SUMM/'parts';PARTS.mkdir(parents=True,exist_ok=True)
assert all(PathName.startswith('wf_v4_') for PathName in DIRS), 'v4 aggregation only reads v4 prediction directories'
assert str(SUMM.parent.name).startswith('wf_v4_'), 'v4 aggregation only writes new v4 directories'
HOR=[1,5,10,30,60];RULES=['main'];months=DEV_MONTHS[12:];TARGETS=['Y_cs_norm','Y_cp_norm','Y_diff_norm','Y_cs_bps','Y_cp_bps']
if os.environ.get('WF_MONTHS'):months=os.environ['WF_MONTHS'].split(',');assert all(m in DEV_MONTHS for m in months)
PAIRS=[('L0','B_own'),('B_own','B'),('L0','B'),('B','B1s'),('B','B_DEV'),('DEV','B_DEV'),('B_DEV','B_DEV_FORM'),('B_DEV_FORM','B_DEV_FORM_STATE'),('B_DEV_FORM_STATE','B_DEV_FORM_STATE_FUND'),('B','B_DEV_FORM_STATE_FUND'),
 ('B_DEV_FORM_STATE_FUND','FULL1s'),('B1s','FULL1s'),('L0','B1s_own'),('B1s_own','B1s'),('L0','B1s'),('B1s','B1s_DEV'),('DEV','B1s_DEV'),('B1s_DEV','B1s_DEV_FORM'),('B1s_DEV_FORM','B1s_DEV_FORM_STATE'),('B1s_DEV_FORM_STATE','FULL1s'),
 ('L0','B1s_oth'),('B1s_oth','B1s'),('L0','B1s_ini'),('L0','B1s_fol'),('B1s_ini','B_role'),('B1s_fol','B_role'),('B1s','B_role'),('B_role','FULL_role'),('FULL1s','FULL_role'),
 ('L0','DEV'),('L0','DRV'),('DEV','DEV_DRV'),('DRV','DEV_DRV'),('B1s','B1s_DEV'),('B1s','B1s_DRV'),('B1s_DEV','B1s_DEV_DRV'),('B1s_DRV','B1s_DEV_DRV'),('B1s_DEV_DRV','B1s_DEV_FORM')]
PAIRS=list(dict.fromkeys(PAIRS+[('FULL1s','FULL1s_AGE')]))
def part(rule,h):
    P=None
    for d in DIRS:
        T=ROOT/d/'tasks';fr=pd.concat([pd.read_parquet(T/f'{m}_h{h}_{rule}_preds.parquet') for m in months],ignore_index=True)
        if P is None:P=fr
        else:
            assert (P.event_id.to_numpy()==fr.event_id.to_numpy()).all();new=[c for c in fr.columns if c not in P.columns];P=pd.concat([P,fr[new]],axis=1)
    M=pd.concat([pd.read_csv(ROOT/d/'tasks'/f'{m}_h{h}_metrics.csv') for d in DIRS for m in months],ignore_index=True);M=M[(M.rule==rule)&(M.horizon==h)]
    days=sorted(P.day.unique());di=P.day.map({x:i for i,x in enumerate(days)}).to_numpy();nd=len(days);rng=np.random.default_rng(20261201+h*10+(rule=='strict'));B=9999;L=7;nb=int(np.ceil(nd/L));st=rng.integers(0,nd-L+1,(B,nb));idx=(st[:,:,None]+np.arange(L)).reshape(B,-1)[:,:nd];yr=P.month.str[:4].to_numpy()
    pooled=[];rows=[];yrows=[];qrows=[]
    for t in TARGETS:
        if f'{t}_actual' not in P:continue
        ok=P[f'{t}_actual'].notna().to_numpy();y=P.loc[ok,f'{t}_actual'].to_numpy();dd=di[ok];yy=yr[ok]
        lay=[c[len(t)+1:] for c in P.columns if c.startswith(t+'_') and c[len(t)+1:] not in('actual',) and P[c].notna().any()]
        pred={l:P.loc[ok,f'{t}_{l}'].to_numpy() for l in lay};sse={l:np.bincount(dd,(y-pred[l])**2,nd) for l in lay};tot=sse['L0'].sum();sst=sse['L0']
        for l in lay:
            mm=M[(M.target==t)&(M.layer==l)]
            pooled.append(dict(rule=rule,horizon=h,target=t,layer=l,r2_in_mean=mm.r2_in.mean(),pooled_oos_r2=1-sse[l].sum()/tot,mean_monthly_r2=mm.oos_r2.mean(),months_positive=int((mm.oos_r2>0).sum()),ic_in_mean=mm.ic_in.mean() if 'ic_in' in mm else np.nan,ic_pooled=np.corrcoef(pred[l],y)[0,1] if l!='L0' else np.nan,ic_rank_in_mean=mm.ic_rank_in.mean() if 'ic_rank_in' in mm else np.nan,ic_rank_val_mean=mm.ic_rank.mean() if 'ic_rank' in mm else np.nan,n_test=len(y)))
            if l!='L0':
                for yv in sorted(set(yy)):
                    s=yy==yv;yrows.append(dict(rule=rule,horizon=h,target=t,layer=l,year=yv,val_r2=1-((y[s]-pred[l][s])**2).sum()/((y[s]-pred['L0'][s])**2).sum(),ic=np.corrcoef(pred[l][s],y[s])[0,1],n=int(s.sum())))
        for a,b in [p for p in PAIRS if p[0] in sse and p[1] in sse]:
            diff=sse[a]-sse[b];bs=diff[idx].sum(1)/sst[idx].sum(1);lo,hi=np.quantile(bs,[.025,.975]);rows.append(dict(rule=rule,horizon=h,target=t,base=a,added=b,r2_gain=diff.sum()/tot,ci_lo=lo,ci_hi=hi,boot_p_gain_le0=float((bs<=0).mean())))
        for l in ['B','B1s','B_DEV_FORM_STATE_FUND','FULL1s','FULL_role']:
            if l in pred:
                q=pd.qcut(pd.Series(pred[l]),5,labels=False,duplicates='drop');g=pd.DataFrame({'q':q,'p':pred[l],'a':y}).groupby('q').agg(n=('a','size'),mean_pred=('p','mean'),mean_actual=('a','mean')).reset_index();g['rule']=rule;g['horizon']=h;g['target']=t;g['layer']=l;qrows.append(g)
    tag=f'{rule}_h{h}';atomic_csv(pd.DataFrame(pooled), PARTS/f'{tag}_pooled.csv',index=False);atomic_csv(pd.DataFrame(rows), PARTS/f'{tag}_increments.csv',index=False);atomic_csv(pd.DataFrame(yrows), PARTS/f'{tag}_yearly.csv',index=False);atomic_csv(pd.concat(qrows), PARTS/f'{tag}_quintiles.csv',index=False);print('PART',tag,len(pooled),len(rows),flush=True)
def merge():
    for name,out in [('pooled','pooled_r2.csv'),('increments','increments.csv'),('yearly','yearly_validation.csv'),('quintiles','quintiles.csv')]:
        atomic_csv(pd.concat([pd.read_csv(PARTS/f'{r}_h{h}_{name}.csv') for r in RULES for h in HOR],ignore_index=True), SUMM/out,index=False)
    M=pd.concat([pd.read_csv(ROOT/d/'tasks'/f'{m}_h{h}_metrics.csv') for d in DIRS for m in months for h in HOR],ignore_index=True);atomic_csv(M, SUMM/'monthly_metrics.csv',index=False)
    sample=M[(M.layer=='L0')&(M.target=='Y_cs_norm')].assign(year=lambda d:d.test_month.str[:4]).groupby(['rule','horizon','year']).agg(n_test=('n_test','sum'),n_train_mean=('n_train','mean')).reset_index().drop_duplicates(['rule','horizon','year']);atomic_csv(sample, SUMM/'sample_by_year.csv',index=False);print('MERGED')
if __name__=='__main__':
    if sys.argv[1]=='merge':merge()
    else:
        if len(sys.argv)>=4:rule,h=sys.argv[2],int(sys.argv[3])
        else:
            k=int(os.environ['SLURM_ARRAY_TASK_ID']);rule,h=RULES[k//5],HOR[k%5]
        part(rule,h)
