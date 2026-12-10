"""T8: registered supp23 cells and per-draw re-estimation of cell weights.

Uses the training-mean R² denominator of supp23, explicitly distinct from
the centered headline R². Also reproduces P2b/P2c under the original target.
"""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import json,ast
import numpy as np
import pandas as pd
from safety import BASE,ROOT,RESULT,parser,authorize,audit,months_between
from consistency import read_signal
from metrics import weights

def cells(d,cfg):
    driver=pd.Categorical(d.driver,categories=['balanced','spot_dominant','perp_dominant']).codes
    db=np.searchsorted([.5,1,2,4],d.D.to_numpy(),side='right')
    act=np.searchsorted(cfg['cuts'],d.act_common.to_numpy(),side='right')
    assert np.all(driver>=0)
    return np.asarray(cfg['mapping'])[db*9+driver*3+act]

def activity(args,d,months,label):
    paths=[ROOT/('dev' if m<'2025' else 'lockbox_'+m[:4])/f'{m}.parquet' for m in months]
    audit(args.output,label,args.sample,months,paths)
    raw=pd.concat([pd.read_parquet(p,columns=['event_id','pre_spot_quote_per_second','pre_perp_quote_per_second']) for p in paths],ignore_index=True)
    raw['act_common']=.5*(np.log1p(raw.pre_spot_quote_per_second)+np.log1p(raw.pre_perp_quote_per_second))
    return d.merge(raw[['event_id','act_common']],on='event_id',validate='one_to_one')

def adjust(d,cell,target,t,h,seed):
    keep=target[cell]>0;d=d.loc[keep];cell=cell[keep]
    y=d[t+'_actual'].to_numpy();p=d[t+'__frozen__O23'].to_numpy();l=d[t+'_L0'].to_numpy()
    se=(y-p)**2;st=(y-l)**2;n=len(d)
    cnt=np.bincount(cell,minlength=45);w=np.divide(n*target,cnt,out=np.zeros(45),where=cnt>0)[cell]
    assert np.isclose(w.sum(),n,atol=1e-7)
    raw=1-se.sum()/st.sum();adj=1-(w*se).sum()/(w*st).sum()
    days,di=np.unique(d.day.astype(str),return_inverse=True);a=np.zeros((len(days),45,3))
    np.add.at(a[:,:,0],(di,cell),1);np.add.at(a[:,:,1],(di,cell),se);np.add.at(a[:,:,2],(di,cell),st)
    bs=(weights(len(days),h,7,seed)@a.reshape(len(days),-1)).reshape(9999,45,3)
    assert np.all(bs[:,:,0][:,target>0]>0),'bootstrap draw lacks registered target cell'
    bw=np.divide(target[None,:],bs[:,:,0],out=np.zeros_like(bs[:,:,0]),where=bs[:,:,0]>0)
    draws=np.column_stack([1-bs[:,:,1].sum(1)/bs[:,:,2].sum(1),1-(bw*bs[:,:,1]).sum(1)/(bw*bs[:,:,2]).sum(1)])
    lo,hi=np.quantile(draws[:,1],[.025,.975])
    return dict(n=n,raw_r2=raw,adjusted_r2=adj,adjusted_lo=lo,adjusted_hi=hi,denominator='training_mean'),draws

def adjust_daily(frame,target,h,seed):
    days=sorted(frame.day.unique());a=np.zeros((len(days),45,3));di=pd.Categorical(frame.day,categories=days).codes
    for j,name in enumerate(['n','se','st']):np.add.at(a[:,:,j],(di,frame.cell.to_numpy()),frame[name].to_numpy())
    a[:,target<=0]=0;total=a.sum(0);cnt=total[:,0];w=np.divide(target,cnt,out=np.zeros(45),where=cnt>0)
    raw=1-total[:,1].sum()/total[:,2].sum();adj=1-(w*total[:,1]).sum()/(w*total[:,2]).sum()
    bs=(weights(len(days),h,7,seed)@a.reshape(len(days),-1)).reshape(9999,45,3)
    assert np.all(bs[:,:,0][:,target>0]>0)
    bw=np.divide(target[None,:],bs[:,:,0],out=np.zeros_like(bs[:,:,0]),where=bs[:,:,0]>0)
    draws=np.column_stack([1-bs[:,:,1].sum(1)/bs[:,:,2].sum(1),1-(bw*bs[:,:,1]).sum(1)/(bw*bs[:,:,2]).sum(1)])
    lo,hi=np.quantile(draws[:,1],[.025,.975])
    return dict(n=int(cnt.sum()),raw_r2=raw,adjusted_r2=adj,adjusted_lo=lo,adjusted_hi=hi,denominator='training_mean'),draws

def formal(args,cfg,references):
    new=activity(args,read_signal(args,args.months,5),args.months,'composition_test');cn=cells(new,cfg)
    references.verify();old=pd.read_parquet(references.REFERENCE/'composition_daily.parquet')
    first=old[old.target=='Y_cs_bps'];cnt=np.bincount(first.cell,weights=first.n,minlength=45)
    newcnt=np.bincount(cn,minlength=45);target=cnt+newcnt;target[(cnt==0)|(newcnt==0)]=0;target/=target.sum();rows=[]
    for t in ['Y_cs_bps','Y_cs_norm']:
        r0,b0=adjust_daily(old[old.target==t],target,5,20261256);r1,b1=adjust(new,cn,target,t,5,20261257)
        rows.extend([dict(period='before',target=t,reference='pooled_before_test',**r0),dict(period='test',target=t,reference='pooled_before_test',**r1)])
        lo,hi=np.quantile(b1-b0,[.025,.975],axis=0)
        rows.append(dict(period='test-before',target=t,reference='pooled_before_test',raw_r2=r1['raw_r2']-r0['raw_r2'],adjusted_r2=r1['adjusted_r2']-r0['adjusted_r2'],raw_lo=lo[0],raw_hi=hi[0],adjusted_lo=lo[1],adjusted_hi=hi[1]))
    pd.DataFrame(rows).to_csv(RESULT/'tables/T8_composition.csv',index=False)

def run(args):
    global RESULT
    RESULT=args.result
    import references
    references.ensure(args)
    cfg=json.loads((references.REFERENCE/'composition_config.json').read_text())
    if args.sample=='oos2026':return formal(args,cfg,references)
    before=months_between('2024-01','2024-12') if args.sample=='pseudo2025' else months_between('2025-01','2025-12')
    old=activity(args,read_signal(args,before,5,reference=True),before,'composition_before')
    new=activity(args,read_signal(args,args.months,5),args.months,'composition_test')
    co=cells(old,cfg);cn=cells(new,cfg);target=np.bincount(np.r_[co,cn],minlength=45).astype(float)
    # Restrict common support just as supp23 drops absent target cells.
    common=(np.bincount(co,minlength=45)>0)&(np.bincount(cn,minlength=45)>0)
    excluded_target=float(target[~common].sum()/target.sum());target[~common]=0;target/=target.sum()
    rows=[];checks=[]
    for scale in ['bps','norm']:
        t='Y_cs_'+scale;out=[];draws=[]
        for i,(label,d,cell) in enumerate([('before',old,co),('test',new,cn)]):
            r,b=adjust(d,cell,target,t,5,20261256+i);rows.append(dict(period=label,target=t,reference='pooled_before_test',excluded_target_share=excluded_target,**r));out.append(r);draws.append(b)
        delta=draws[1]-draws[0];lo,hi=np.quantile(delta,[.025,.975],axis=0)
        rows.append(dict(period='test-before',target=t,reference='pooled_before_test',raw_r2=out[1]['raw_r2']-out[0]['raw_r2'],adjusted_r2=out[1]['adjusted_r2']-out[0]['adjusted_r2'],raw_lo=lo[0],raw_hi=hi[0],adjusted_lo=lo[1],adjusted_hi=hi[1],denominator='training_mean'))
    # Same-scope point reconciliation under supp23's frozen global composition.
    if args.sample=='pseudo2025':
        ref=pd.read_csv(BASE/'results/2026-12-05_supp23_horizon_composition/tables/composition_o23_h5.csv')
        for label,months in [('P2b',before),('P2c',months_between('2025-01','2025-12'))]:
            d=activity(args,read_signal(args,months,5,reference=True),months,'composition_legacy_'+label);cell=cells(d,cfg)
            for t in ['Y_cs_bps','Y_cs_norm']:
                r,_=adjust(d,cell,np.asarray(cfg['target']),t,5,20261252)
                reference=ref[(ref.period==label)&(ref.target==t)].iloc[0]
                for metric in ['raw_r2','adjusted_r2']:
                    error=abs(r[metric]-reference[metric]);checks.append(dict(period=label,target=t,metric=metric,max_abs_error=error,passed=error<1e-9))
    pd.DataFrame(rows).to_csv(RESULT/'tables/T8_composition.csv',index=False)
    pd.DataFrame(checks).to_csv(RESULT/'tables/composition_reconciliation.csv',index=False)
    assert all(r['passed'] for r in checks)
    print('COMPOSITION',len(rows),'reconciliation',len(checks),'max_error',max((r['max_abs_error'] for r in checks),default=0),flush=True)

if __name__=='__main__':run(authorize(parser(__doc__).parse_args()))
