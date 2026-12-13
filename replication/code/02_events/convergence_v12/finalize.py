# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
from common import *
def main():
 monthly=pd.concat([pd.read_csv(PART/'months'/f'{m}_monthly.csv') for m in MONTHS],ignore_index=True)
 period=pd.concat([pd.read_csv(p) for p in sorted((PART/'periods').glob('*.csv'))],ignore_index=True)
 assert len(period)==135 and not period.duplicated(['period']+KEY).any()
 put(monthly,TABLE/'monthly.csv');put(period,TABLE/'period.csv')
 composition=pd.concat([pd.read_csv(PART/'months'/f'{m}_counts.csv') for m in MONTHS]);put(composition,TABLE/'composition.csv')
 data=pd.concat([pd.read_parquet(PART/'months'/f'{m}_daily.parquet') for m in MONTHS],ignore_index=True)
 full=[];overall=[];special=[]
 for key,a in data.groupby(KEY,sort=False):
  h,drv,db=key;meta=dict(zip(KEY,key));a=a.sort_values('day');overall.append(summarize(a,h,7,dict(**meta,period='ALL')))
  for label,mask in [('2020',a.day.str.startswith('2020')),('P0_2021plus',(a.day>='2021-01-01')&(a.day<'2022-07-08'))]:
   special.append(summarize(a.loc[mask],h,7,dict(**meta,period=label)))
  for m,q in a.groupby('month'):
   s=q[COLS].sum().to_numpy(float);full.append(dict(**meta,month=m,**dict(zip(COLS,s)),**dict(zip(METRICS,values(s)))))
 put(full,TABLE/'monthly_full_calendar.csv');put(overall,TABLE/'overall.csv');put(special,TABLE/'period_2020_separate.csv')
 stab=[];rolling=[]
 for key,g in monthly.groupby(['period']+KEY,sort=False):
  p,h,drv,db=key;g=g.sort_values('month');ref=period.loc[(period.period==p)&(period.horizon==h)&(period.driver==drv)&(period.D_bin==db)].iloc[0]
  x=np.array([(int(m[:4])-2020)*12+int(m[5:])-1 for m in g.month],float)
  for metric in ['L_ratio','F_ratio','T_ratio']:
   valid=(g.n>=1000)&np.isfinite(g[metric]);gg=g.loc[valid];xx=x[valid];y=gg[metric].to_numpy();center=ref[metric];nn=len(y)
   within=float((np.abs(y-center)<=.10).mean()) if nn else np.nan
   jump=np.abs(np.diff(y))[np.diff(xx)==1];maxjump=float(jump.max()) if len(jump) else np.nan
   cls='stable' if nn and within>=.8 and (not len(jump) or maxjump<=.20) else 'fluctuating' if nn and within>=.6 else 'high variability' if nn else 'unavailable'
   slope=float(np.polyfit(xx,y,1)[0]) if nn>=2 else np.nan;span=int(x.max()-x.min()+1)
   stab.append(dict(period=p,horizon=h,driver=drv,D_bin=db,metric=metric,period_value=center,months_total=len(g),months_eligible=nn,months_excluded=len(g)-nn,within_010_share=within,max_adjacent_jump=maxjump,slope_per_month=slope,calendar_months=span,slope_times_months=slope*span,drift=bool(abs(slope*span)>.1),stability=cls,fee_window=p=='P1'))
   s=pd.Series(g[metric].where(valid).to_numpy(),index=pd.PeriodIndex(g.month,freq='M')).reindex(pd.period_range(g.month.min(),g.month.max(),freq='M'))
   for mm,v in s.rolling(3,min_periods=3).mean().items():rolling.append(dict(period=p,horizon=h,driver=drv,D_bin=db,metric=metric,month=str(mm),rolling_3m=v))
 put(stab,TABLE/'curve_stability.csv');put(rolling,TABLE/'curve_rolling.csv');put(stab,TABLE/'verdict.csv')
 shifts=[]
 for h in HORIZONS:
  for drv in DRIVERS:
   for db in DBINS:
    z=period.loc[(period.horizon==h)&(period.driver==drv)&(period.D_bin==db)].set_index('period')
    for a,b in zip(list(PERIODS)[:-1],list(PERIODS)[1:]):
     for metric in ['L_ratio','F_ratio','T_ratio']:shifts.append(dict(horizon=h,driver=drv,D_bin=db,metric=metric,from_period=a,to_period=b,from_value=z.loc[a,metric],to_value=z.loc[b,metric],difference=z.loc[b,metric]-z.loc[a,metric],scope='Adjacent-period pooled point difference, independent of curve stability classification'))
 put(shifts,TABLE/'level_shifts.csv');print('finalized',len(monthly),len(period),len(stab),flush=True)
 gaps=[]
 for keys,g in period.loc[period.driver.isin(DRIVERS[:2])].groupby(['period','horizon','D_bin']):
  a=g.set_index('driver');pp,hh,bb=keys
  for metric in ['L_ratio','F_ratio','T_ratio']:
   left=float(a.loc['spot_dominant',metric]);right=float(a.loc['perp_dominant',metric]);gaps.append(dict(period=pp,horizon=hh,D_bin=bb,metric=metric,spot_led=left,perp_led=right,perp_minus_spot=right-left,scope='Pooled driver point difference; no symmetry test'))
 put(gaps,TABLE/'driver_gaps.csv')
if __name__=='__main__':main()
