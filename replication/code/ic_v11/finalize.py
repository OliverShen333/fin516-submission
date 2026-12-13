# Resolve all research paths through the public package configuration.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / 'config.py').is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
_fin_sys.path.insert(0, str(_fin_package.parent))
"""Merge independent monthly/period parts; descriptive stability and evidence."""
from replication.code.ic_v11.common import *
def merge():
    month=pd.concat([pd.read_csv(PART/'months'/f'{m}_metrics.csv') for m in MONTHS],ignore_index=True)
    period=pd.concat([pd.read_csv(p) for p in sorted((PART/'periods').glob('*_metrics.csv'))],ignore_index=True)
    physical=pd.concat([pd.read_csv(p) for p in sorted((PART/'periods').glob('*_physical_audit.csv'))],ignore_index=True)
    details=pd.concat([pd.read_csv(p) for p in sorted((PART/'periods').glob('*_details.csv'))],ignore_index=True)
    for a in [month,period]:a['unit']=np.where(a.metric.eq('quintile_spread'),np.where(a.scale.eq('bps'),'bp','multiples of D'),'dimensionless')
    put(month,TABLE/'monthly_metrics.csv');put(period,TABLE/'period_metrics.csv');put(physical,TABLE/'physical_audit.csv')
    r2=pd.concat([details.assign(population='dominant_drivers_role_mapped'),physical.assign(population=physical.driver+'_physical')],ignore_index=True)
    r2['sst_difference']=r2.sst_l0-r2.sst_cell
    r2['sst_difference_share']=r2.sst_difference/r2.sst_l0
    r2['r2_train_minus_centered']=r2.r2_train-r2.r2_centered
    r2['l0_baseline_raises_r2']=r2.r2_train_minus_centered>0
    r2['r2_train_minus_ic2']=r2.r2_train-r2.ic2
    r2['r2_centered_minus_ic2']=r2.r2_centered-r2.ic2
    r2['baseline_identity_rhs']=r2.sse*r2.sst_difference/(r2.sst_l0*r2.sst_cell)
    r2['squared_mean_gap']=(r2.y_mean-r2.l0_mean)**2
    # OLS-with-intercept optimum explains r2_centered versus IC²; serialized SSE
    # can leave a float32 arithmetic residual, explicitly retained below.
    r2['prediction_mean']=np.nan
    for i,row in r2.iterrows():
        if row.population=='dominant_drivers_role_mapped':
            fp=PART/'periods'/f'{row.period}_h{row.horizon}_{row.driver}_daily.parquet';a=pd.read_parquet(fp)
            a=a.loc[a.D_bin.eq(row.D_bin)&a.role.eq(row.role)&a.scale.eq(row.scale)]
            s=a[COLS].sum();vx=s.xx-s.x*s.x/s.n;vy=s.yy-s.y*s.y/s.n;cov=s.xy-s.x*s.y/s.n
            r2.at[i,'prediction_mean']=s.x/s.n
            r2.at[i,'mean_calibration_penalty']=s.n*(s.x/s.n-s.y/s.n)**2/vy
            r2.at[i,'slope_calibration_penalty']=(vx-cov)**2/(vx*vy) if vx>0 and vy>0 else np.nan
            exact_sse=s.xx+s.yy-2*s.xy
            r2.at[i,'serialized_sse_residual']=(s.sse-exact_sse)/vy
    put(r2,TABLE/'r2_vs_ic.csv')
    stability=[];rolling=[];shifts=[];order=['P0','P1','P2a','P2b','P2c']
    serieskeys=KEY+['metric']
    for keys,g in month.loc[month.metric.isin(['ic','rank_ic'])&month.period.isin(order)].groupby(serieskeys,sort=True):
        meta=dict(zip(serieskeys,keys));periodmeans={}
        for p in order:
            gg=g.loc[g.period==p].sort_values('month').copy();gg['month_id']=[(int(m[:4])-2021)*12+int(m[5:7])-1 for m in gg.month]
            valid=(~gg.small_sample)&np.isfinite(gg.value);good=gg.loc[valid];n=len(good);mean=good.value.mean();periodmeans[p]=(mean,n)
            sd=good.value.std(ddof=1) if n>=2 else np.nan
            frac=float(np.mean(abs(good.value-mean)<=.05)) if n else np.nan
            diffs=[abs(b.value-a.value) for a,b in zip(good.itertuples(),list(good.itertuples())[1:]) if b.month_id-a.month_id==1]
            jump=max(diffs) if diffs else np.nan
            slope=np.polyfit(good.month_id,good.value,1)[0] if n>=2 else np.nan
            if p not in ['P0','P2a','P2b','P2c']:label='P1 separately' if p=='P1' else None
            elif n<2:label=None
            elif sd>.08 or (np.isfinite(jump) and jump>.15):label='high variability'
            elif sd<=.04 and frac>=.8 and (not np.isfinite(jump) or jump<=.10):label='stable'
            else:label='fluctuating'
            drift=bool(abs(slope*n)>.05) if np.isfinite(slope) else None
            stability.append(dict(**meta,period=p,months_total=len(gg),months_eligible=n,months_excluded=len(gg)-n,mean=mean,std_ddof1=sd,within_005_share=frac,max_adjacent_jump=jump,slope_per_month=slope,slope_times_months=slope*n,stability=label,drift=drift,drift_direction=('increase' if slope>0 else 'decrease') if drift else '',formal_classification=p!='P1'))
            for j,row in enumerate(gg.itertuples()):
                ss=gg.iloc[max(0,j-2):j+1]
                ma=float(ss.value.mean()) if len(ss)==3 and not ss.small_sample.any() and np.isfinite(ss.value).all() and np.diff(ss.month_id).tolist()==[1,1] else np.nan
                rolling.append(dict(**meta,period=p,month=row.month,eligible=bool(not row.small_sample and np.isfinite(row.value)),value=row.value,rolling_3month=ma))
        for earlier,later in zip(order,order[1:]):
            a,na=periodmeans[earlier];b,nb=periodmeans[later]
            def pooled(p):return period.loc[period.period.eq(p)&period.horizon.eq(meta['horizon'])&period.driver.eq(meta['driver'])&period.D_bin.eq(meta['D_bin'])&period.role.eq(meta['role'])&period.scale.eq(meta['scale'])&period.metric.eq(meta['metric']),'value'].item()
            shifts.append(dict(**meta,earlier_period=earlier,later_period=later,earlier_monthly_mean=a,later_monthly_mean=b,monthly_mean_difference=b-a,earlier_months=na,later_months=nb,earlier_pooled=pooled(earlier),later_pooled=pooled(later),pooled_difference=pooled(later)-pooled(earlier),interpretation='Between-period level difference; descriptive'))
    stab=pd.DataFrame(stability);put(stab,TABLE/'curve_stability_ic.csv');put(rolling,TABLE/'curve_rolling_ic.csv');put(shifts,TABLE/'level_shifts_ic.csv')
    put(stab.rename(columns={'stability':'verdict'}),TABLE/'verdict.csv')
    flagged=month.drop_duplicates(['month','period']+KEY)
    fp=period.drop_duplicates(['period']+KEY)
    put([dict(scope=name,total_units=len(a),quintile_groups_lt5=int((a.quintile_groups<5).sum()),zero_variance_x=int(a.zero_variance_x.sum()),zero_variance_y=int(a.zero_variance_y.sum()),small_sample=int(a.small_sample.sum())) for name,a in [('monthly',flagged),('period',fp)]],TABLE/'affected_units.csv')
    print('merged',len(month),len(period),len(stab),flush=True)
if __name__=='__main__':merge()
