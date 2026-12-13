# Resolve all research paths through the public package configuration.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / 'config.py').is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
_fin_sys.path.insert(0, str(_fin_package.parent))
"""Common cell mapping and reweighted R2, horizon-parallel parts."""
import sys,json,os
from replication.code.regime_v9.common import *

DRIVERS=['balanced','spot_dominant','perp_dominant']
def basecells(df,cuts):
    db=np.searchsorted([.5,1,2,4],df.D.to_numpy(),side='right')
    driver=pd.Categorical(df.driver,categories=DRIVERS).codes
    assert np.all(driver>=0)
    act=np.searchsorted(cuts,df.act_common.to_numpy(),side='right')
    return db*9+driver*3+act

def prepare():
    df=readpred('roll',1,columns=['event_id','day','D','driver','act_common'])
    cuts=np.quantile(df.act_common,[1/3,2/3]);assert cuts[0]<cuts[1]
    orig=basecells(df,cuts);counts=np.zeros((6,45),int)
    for i,p in enumerate(PERIODS):counts[i]=np.bincount(orig[mask(df,p)],minlength=45)
    mapping=np.arange(45);logs=[]
    def merge(ids,why):
        old=np.unique(mapping[ids]);new=int(old.min());mapping[np.isin(mapping,old)]=new
        logs.append(dict(reason=why,old_cells=old.tolist(),new_cell=new,base_cells=ids.tolist()))
    def adequate(ids):
        return all(np.all(counts[:,mapping==c].sum(axis=1)>=500) for c in np.unique(mapping[ids]))
    for d in range(5):
        ids=np.arange(d*9,(d+1)*9)
        if adequate(ids):continue
        for driver in range(3):merge(d*9+driver*3+np.array([0,1]),'adjacent activity low plus medium')
        if adequate(ids):continue
        for driver in range(3):merge(d*9+driver*3+np.array([0,1,2]),'activity low-medium plus high')
        if adequate(ids):continue
        merge(d*9+np.arange(6),'driver balanced plus spot_dominant')
        if adequate(ids):continue
        merge(ids,'driver balanced plus spot plus perpetual')
    for d in range(5):
        ids=np.arange(d*9,(d+1)*9)
        if adequate(ids):continue
        candidates=[x for x in [d-1,d+1] if 0<=x<5]
        other=max(candidates,key=lambda x:np.sum((orig//9)==x))
        merge(np.r_[ids,np.arange(other*9,(other+1)*9)],'D cell below 500 merged with the larger adjacent D cell')
    # Repeat only if an already merged D range still lacks 500 observations in a period.
    while not adequate(np.arange(45)):
        bad=next(c for c in np.unique(mapping) if not np.all(counts[:,mapping==c].sum(axis=1)>=500))
        ids=np.flatnonzero(mapping==bad);dbins=np.unique(ids//9)
        candidates=[d for d in [int(dbins.min())-1,int(dbins.max())+1] if 0<=d<5]
        if not candidates:break
        other=max(candidates,key=lambda x:np.sum((orig//9)==x))
        merge(np.r_[ids,np.arange(other*9,(other+1)*9)],'Merged D cell still below 500; merge adjacent D cell')
    final=mapping[orig];totals=np.bincount(final,minlength=45);target=totals/totals.sum()
    missing=[]
    for c in np.unique(final):
        if any(np.sum(final[mask(df,p)]==c)==0 for p in PERIODS):missing.append(int(c))
        else:assert all(np.sum(final[mask(df,p)]==c)>=500 for p in PERIODS)
    target[missing]=0;target/=target.sum()
    config=dict(cuts=cuts.tolist(),mapping=mapping.tolist(),target=target.tolist(),missing_cells=missing,merges=logs,cut_population='2021-2025 K5S validation events with h1 calendar boundary',cut_n=len(df))
    path=OUT/'composition_config.json'
    if path.exists():raise FileExistsError(path)
    path.write_text(json.dumps(config,ensure_ascii=False,indent=2))
    write([dict(quantile=1/3,value=cuts[0],n=len(df)),dict(quantile=2/3,value=cuts[1],n=len(df))],'activity_cutpoints')
    rows=[]
    for p in PERIODS:
        sel=mask(df,p);n=sel.sum()
        for c in range(45):
            rows.append(dict(period=p,base_cell=c,D_bin=c//9,driver=DRIVERS[(c%9)//3],activity_tertile=c%3,n=int(np.sum(orig[sel]==c)),merged_cell=int(mapping[c]),period_n=int(n),excluded=int(mapping[c]) in missing))
    write(rows,'composition_cells')
    print('composition prepared',config['cut_n'],cuts,len(np.unique(final)),flush=True)

def part(h):
    cfg=json.loads((OUT/'composition_config.json').read_text());df=readpred('roll',h)
    cells=np.array(cfg['mapping'])[basecells(df,cfg['cuts'])];target=np.array(cfg['target']);rng=np.random.default_rng(20261202+10*h)
    cache={};rows=[]
    for p in PERIODS:
        sel=mask(df,p);sub=df.loc[sel];c=cells[sel];keep=target[c]>0;deleted=1-keep.mean();sub=sub.loc[keep];c=c[keep]
        n=len(sub);cnt=np.bincount(c,minlength=45);w=np.divide(n*target,cnt,out=np.zeros(45),where=cnt>0)[c]
        assert np.isclose(w.sum(),n,atol=1e-7)
        for t in TARGETS:
            y=sub[t+'_actual'].to_numpy();st=squared(y,sub[t+'_L0'].to_numpy())
            for l in ['B1s','FULL1s']:
                se=squared(y,sub[t+'_'+l].to_numpy());raw=1-se.sum()/st.sum();adj=1-(w*se).sum()/(w*st).sum()
                # Daily-cell counts and error sums support full re-estimation of weights in every draw.
                days,di=np.unique(sub.day.astype(str),return_inverse=True);a=np.zeros((len(days),45,3))
                np.add.at(a[:,:,0],(di,c),1);np.add.at(a[:,:,1],(di,c),se);np.add.at(a[:,:,2],(di,c),st)
                values=[]
                for b in samples(a,h,rng):
                    # samples sums only the day dimension; target composition is fixed externally.
                    assert np.all(b[:,:,0][:,target>0]>0),'bootstrap draw lacks a target-composition cell'
                    bw=np.divide(target[None,:],b[:,:,0],out=np.zeros_like(b[:,:,0]),where=b[:,:,0]>0)
                    r=1-b[:,:,1].sum(1)/b[:,:,2].sum(1);v=1-(bw*b[:,:,1]).sum(1)/(bw*b[:,:,2]).sum(1)
                    values.append(np.column_stack([r,v]))
                bs=np.concatenate(values);cache[p,t,l]=(raw,adj,bs)
                lo,hi=ci(bs[:,1]);rows.append(dict(period=p,horizon=h,target=t,layer=l,n=n,excluded_share=deleted,weight_sum=w.sum(),raw_r2=raw,adjusted_r2=adj,ci_lo=lo,ci_hi=hi,unit_weights_r2=1-np.sum(np.ones(n)*se)/np.sum(np.ones(n)*st)))
    differences=pd.read_csv(PARTS/f'period_differences_h{h}.csv')
    for new,old in PAIRS:
        for t in TARGETS:
            for l in ['B1s','FULL1s']:
                raw,adj,b=cache[new,t,l];r0,a0,b0=cache[old,t,l];rawstep=raw-r0;adjstep=adj-a0
                rawbs=b[:,0]-b0[:,0];adjbs=b[:,1]-b0[:,1];ratio=adjstep/rawstep if rawstep else np.nan
                ratio_bs=np.divide(adjbs,rawbs,out=np.full(REPS,np.nan),where=rawbs!=0);lo,hi=ci(adjbs);rlo,rhi=ci(ratio_bs)
                detected=differences.loc[(differences.comparison==new+'-'+old)&(differences.target==t)&(differences.layer==l)&(differences.metric=='r2'),'verdict'].item()=='change'
                label=('primarily relationship change' if ratio>=.7 else 'primarily composition change' if ratio<=.3 else 'both') if detected else 'not applicable'
                rows.append(dict(comparison=new+'-'+old,horizon=h,target=t,layer=l,raw_step=rawstep,adjusted_step=adjstep,step_ci_lo=lo,step_ci_hi=hi,ratio=ratio,ratio_ci_lo=rlo,ratio_ci_hi=rhi,verdict=label))
    write(rows,'composition_adjusted',h)
    print('composition complete',h,flush=True)
if __name__=='__main__':
    if sys.argv[1]=='prepare':prepare()
    else:part([1,5,60][int(os.environ.get('SLURM_ARRAY_TASK_ID',sys.argv[1]))])
