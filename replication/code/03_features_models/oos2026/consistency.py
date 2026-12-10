"""T1--T10 registered calendar comparisons; legacy reconciliation is separate."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
from safety import BASE,ROOT,RESULT,parser,authorize,audit,months_between
from metrics import series,estimate,role_arrays,grade,NAMES
import numpy as np
import pandas as pd
from scipy.stats import t as student_t

KEYS=['horizon','driver','role','scale','model']

def read_signal(args,months,h,protocol='A',reference=False):
    if reference:
        paths=[ROOT/'wf_v21_final23/tasks'/f'{m}_h{h}_trees.parquet' for m in months]
        mpaths=[ROOT/'wf_v21_final23/tasks'/f'{m}_h{h}_mlp.parquet' for m in months]
    else:paths=[args.output/protocol/'signal'/f'{m}_h{h}.parquet' for m in months];mpaths=[]
    audit(args.output,f'consistency_{protocol}_{h}_{months[0]}_{months[-1]}_{reference}',args.sample,months,paths+mpaths)
    parts=[]
    for i,p in enumerate(paths):
        d=pd.read_parquet(p)
        if reference:
            mlp=pd.read_parquet(mpaths[i]).rename(columns=lambda c:c.replace('__mlp','__frozen__N23'));d=d.merge(mlp,on='event_id',validate='one_to_one')
        parts.append(d)
    return pd.concat(parts,ignore_index=True)

def slope_ci(x,y):
    ok=np.isfinite(y);x=np.asarray(x)[ok];y=np.asarray(y)[ok]
    if len(x)<3:return dict(slope=np.nan,slope_lo=np.nan,slope_hi=np.nan)
    X=np.column_stack([np.ones(len(x)),x]);beta=np.linalg.lstsq(X,y,rcond=None)[0]
    s2=np.sum((y-X@beta)**2)/(len(x)-2);se=np.sqrt(s2*np.linalg.inv(X.T@X)[1,1]);width=student_t.ppf(.975,len(x)-2)*se
    return dict(slope=beta[1],slope_lo=beta[1]-width,slope_hi=beta[1]+width,interval_method='OLS Student-t residual interval')

def run(args):
    global RESULT
    RESULT=args.result
    import references
    references.ensure(args)
    tag=args.months[0]+'_'+args.months[-1]
    month=pd.read_csv(RESULT/'tables'/f'monthly_metrics_{tag}.csv');a=month[month.protocol=='A']
    pooled=[];paired=[];grades=[];curves=[];coverage=[];trends=[];halves=[];levels=[];aging=[];subsets=[]
    for key,g in a.groupby(KEYS):
        g=g.sort_values('month');meta=dict(zip(KEYS,key));grades.append(dict(**meta,**grade(g),legacy_grade=grade(g,True)['grade']))
        for name in NAMES:
            roll=g[name].rolling(3,min_periods=3).mean()
            for (_,r),ma in zip(g.iterrows(),roll):curves.append(dict(**meta,month=r.month,metric=name,value=r[name],lo=r[name+'_lo'],hi=r[name+'_hi'],rolling_3month=ma,n=r.n))
        for name in ['ic','r2_centered']:trends.append(dict(**meta,metric=name,**slope_ci(np.arange(len(g)),g[name].to_numpy())))
    refmonths=months_between('2024-01','2024-12') if args.sample=='pseudo2025' else months_between('2025-01','2025-12')
    half1=[m for m in args.months if int(m[-2:])<=6];half2=[m for m in args.months if int(m[-2:])>=7]
    oldmonth=pd.read_csv(references.REFERENCE/'monthly_metrics.csv')
    for h in [1,5]:
        df=read_signal(args,args.months,h);ref=read_signal(args,refmonths,h,reference=True) if args.sample=='pseudo2025' else None
        rr,pp=series(df,h,'A','ALL',block=7);pooled+=rr;paired+=pp
        rmap={(r['driver'],r['role'],r['scale'],r['model']):r for r in rr}
        for key,g in a[a.horizon==h].groupby(KEYS):
            meta=dict(zip(KEYS,key));p=rmap.get(tuple(meta[k] for k in ['driver','role','scale','model']))
            if p is None:continue
            for metric in ['ic','r2_centered']:
                valid=g[(g.n>=1000)&np.isfinite(g[metric])&np.isfinite(g[metric+'_lo'])&np.isfinite(g[metric+'_hi'])]
                cover=(valid[metric+'_lo']<=p[metric])&(valid[metric+'_hi']>=p[metric]);rate=float(cover.mean())
                verdict='broad monthly consistency' if rate>=.9 else 'some months depart' if rate>=.7 else 'monthly inconsistency' if len(valid) else 'undetermined'
                coverage.append(dict(**meta,metric=metric,n_months=len(g),months_eligible=len(valid),months_excluded=len(g)-len(valid),covered=int(cover.sum()),coverage=rate,pooled=p[metric],verdict=verdict,definition='month 95% CI covers own pooled point; RR2 monthly.py eligibility n>=1000; independent local implementation'))
            for role in [meta['role']]:
                mask=df.driver.isin(['spot_dominant','perp_dominant']) if meta['driver']=='combined' else df.driver==meta['driver'];cur=df[mask]
                if len(cur)<2:continue
                y=role_arrays(cur,role,meta['scale']);x=role_arrays(cur,role,meta['scale'],meta['model']);l=role_arrays(cur,role,meta['scale'],'L0')
                cy,cb=estimate(cur,y,x,l,h,7)
                hist=oldmonth[(oldmonth.horizon==h)&(oldmonth.driver==meta['driver'])&(oldmonth.role==role)&(oldmonth.scale==meta['scale'])&(oldmonth.model==meta['model'])&oldmonth.period.isin(['P2b','P2c'])].ic
                for period in ['P2b','P2c']:
                    point,bb=references.cell(meta,period,h)
                    if point is None:continue
                    lo,hi=np.nanquantile(cb-bb,[.025,.975],axis=0)
                    for j,name in enumerate(NAMES):levels.append(dict(**meta,reference=period,metric=name,delta=cy[name]-point[j],delta_lo=lo[j],delta_hi=hi[j],historical_ic_min=hist.min(),historical_ic_max=hist.max(),inside_range=bool(hist.min()<=cy['ic']<=hist.max()),inside_mean_2sd=bool(abs(cy['ic']-hist.mean())<=2*hist.std())))
                if half1 and half2:
                    ds=[];pts=[]
                    for i,mos in enumerate([half1,half2]):
                        d=cur[cur.month.isin(mos)];pt,bs=estimate(d,role_arrays(d,role,meta['scale']),role_arrays(d,role,meta['scale'],meta['model']),role_arrays(d,role,meta['scale'],'L0'),h,7,20261206+h*10+i);pts.append(pt);ds.append(bs)
                    low,high=np.nanquantile(ds[1]-ds[0],[.025,.975],axis=0)
                    for metric in ['ic','r2_centered']:
                        j=NAMES.index(metric);halves.append(dict(**meta,metric=metric,delta=pts[1][metric]-pts[0][metric],delta_lo=low[j],delta_hi=high[j]))
        # Training-reference D tertiles, frozen before test evaluation.
        if args.sample=='pseudo2025':cuts=np.quantile(ref.D,[1/3,2/3])
        else:
            cutrow=pd.read_csv(references.REFERENCE/'D_cutpoints.csv').set_index('h').loc[h];cuts=np.array([cutrow.cut1,cutrow.cut2])
        labels=np.searchsorted(cuts,df.D.to_numpy(),side='right')
        populations=[('test',df,labels)]
        if ref is not None:populations.append(('reference',ref,np.searchsorted(cuts,ref.D.to_numpy(),side='right')))
        else:subsets+=references.subset_rows('P2c',h)
        for label,pop,lab in populations:
            ss=[('D_tertile_'+str(j+1),(lab==j)&pop.driver.isin(['spot_dominant','perp_dominant']).to_numpy()) for j in range(3)]
            r,_=series(pop,h,label,'ALL',subsets=ss,block=7)
            leader,_=series(pop,h,label,'ALL',block=7);r+=leader
            for z in r:z['D_cut_1']=cuts[0];z['D_cut_2']=cuts[1]
            subsets+=r
            for mo,mm in pop.groupby('month'):
                bins=np.searchsorted(cuts,mm.D.to_numpy(),side='right')
                ss=[('D_tertile_'+str(j+1),(bins==j)&mm.driver.isin(['spot_dominant','perp_dominant']).to_numpy()) for j in range(3)]
                r,_=series(mm,h,label,mo,subsets=ss,block=3)
                for z in r:z['D_cut_1']=cuts[0];z['D_cut_2']=cuts[1]
                subsets+=r
    b=month[month.protocol=='B'];j=a.merge(b,on=['month']+KEYS,suffixes=('_A','_B'),validate='one_to_one')
    for key,g in j.groupby(KEYS):
        g=g.sort_values('month');delta=g.ic_B-g.ic_A
        sl=slope_ci(np.arange(1,len(g)+1),delta.to_numpy())
        for age,(_,r),d in zip(range(1,len(g)+1),g.iterrows(),delta):aging.append(dict(zip(KEYS,key),month=r.month,age_months=age,delta_ic=d,**sl))
    tb=RESULT/'tables'
    dev=oldmonth[oldmonth.period.isin(['P2a','P2b','P2c'])&oldmonth.model.isin(['O23','T23','N23'])].copy()
    dev.to_csv(tb/'T1_development_monthly.csv',index=False)
    for rows,name in [(pooled,'pooled_metrics'),(paired,'pooled_paired'),(grades,'T2_grades'),(curves,'T1_curves'),(coverage,'T4_coverage'),(trends,'T5_trends'),(halves,'T6_halves'),(levels,'T3_levels'),(aging,'T9_aging'),(subsets,'T10_subsets')]:pd.DataFrame(rows).to_csv(tb/f'{name}.csv',index=False)
    legacy=pd.read_csv(references.REFERENCE/'stability.csv');legacy=legacy[(legacy.period=='P2c')&(legacy.metric=='ic')]
    check=pd.DataFrame(grades).merge(legacy,on=KEYS,suffixes=('','_development'))
    check['same_month_scope']=check.n_months==check.n_months_development;check['same_grade']=check.grade==check.grade_development
    check.to_csv(tb/'T2_development_comparison.csv',index=False)
    matched=[]
    for key,g in a.groupby(KEYS):
        meta=dict(zip(KEYS,key));old=oldmonth[oldmonth.month.isin(args.months)]
        for k,v in meta.items():old=old[old[k]==v]
        if len(old)!=len(g):continue
        newgrade=grade(g,True);oldgrade=grade(old,True)
        matched.append(dict(**meta,months=len(g),grade=newgrade['grade'],reference_grade=oldgrade['grade'],max_abs_error=abs(newgrade['std']-oldgrade['std']),passed=newgrade['grade']==oldgrade['grade'] and abs(newgrade['std']-oldgrade['std'])<1e-9))
    pd.DataFrame(matched).to_csv(tb/'T2_matched_month_reconciliation.csv',index=False)
    assert all(r['passed'] for r in matched)
    print('CONSISTENCY',len(grades),'grades',len(coverage),'coverage cells',flush=True)

if __name__=='__main__':run(authorize(parser(__doc__).parse_args()))
