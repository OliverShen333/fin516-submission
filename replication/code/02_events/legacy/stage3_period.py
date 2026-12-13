# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
_fin_sys.path.insert(0, str(_fin_package / "code/01_data"))
from stage_io import frame as _atomic_frame, text as _atomic_text
from stage3_conditional import *
K=R/'derived/stage3_period_v1';Z=P/'period';K.mkdir(parents=True,exist_ok=True);Z.mkdir(parents=True,exist_ok=True);HH=[1,5,60];FG=['spot_dominant','perp_dominant','balanced'];PE=['early','late']
RAWCOL=['grid_us','vwap1','quantity','buy_quantity','agg_count','last']
def rollsum(a,ix,width=120):
 c=np.r_[0.,np.cumsum(np.nan_to_num(a,nan=0.))];return c[ix]-c[np.maximum(0,ix-width)]
def monthly():
 mo=MONTHS[int(os.environ['SLURM_ARRAY_TASK_ID'])];j=MONTHS.index(mo);arrays={};activity=[];checks=0
 for market in ['spot','perp']:
  d=pd.read_parquet(B/mo/f'{market}.parquet',columns=RAWCOL);n=len(d);startclock=(int(d.grid_us.iloc[0])+1)//1000000;pad=0
  if j:
   prev=pd.read_parquet(B/MONTHS[j-1]/f'{market}.parquet',columns=RAWCOL,filters=[('grid_us','>=',(startclock-121)*1000000)]).tail(120);pad=len(prev);d=pd.concat([prev,d],ignore_index=True)
  clock=(d.grid_us.to_numpy()+1)//1000000;q=d.quantity.to_numpy();v=d.vwap1.to_numpy();buy=d.buy_quantity.to_numpy();count=d.agg_count.to_numpy();last=d['last'].to_numpy();occupied=np.isfinite(v);quote=np.where(occupied,q*v,0.);ret=np.r_[np.nan,1e4*np.diff(np.log(v))];ret[~np.r_[False,np.diff(clock)==1]]=np.nan
  arrays[market]=dict(clock=clock,q=q,buy=buy,count=count,quote=quote,valid=occupied,ret=ret,pad=pad,n=n)
  for k in range(n//86400):
   sl=slice(pad+k*86400,pad+(k+1)*86400);pos=occupied[sl];r=ret[sl];known=np.isfinite(r);tick=np.abs(last[sl]*10-np.round(last[sl]*10))<1e-5
   activity.append(dict(day=pd.to_datetime(clock[pad+k*86400]-1,unit='s',utc=True).strftime('%Y-%m-%d'),month=mo,market=market,calendar_s=86400,active_s=int(pos.sum()),quantity_btc=float(q[sl].sum()),buy_quantity_btc=float(buy[sl].sum()),quote_usdt=float(quote[sl].sum()),agg_records=int(count[sl].sum()),return_pairs=int(known.sum()),return_sq_sum=float(np.nansum(r*r)),last_on_01_grid_active=int((tick&pos).sum())))
  # Strictly past interval, calendar seconds, no current event second included.
  assert pad==arrays['spot']['pad'] if market=='perp' else True
 s=arrays['spot'];p=arrays['perp'];assert np.array_equal(s['clock'],p['clock']);clock=s['clock'];paired=s['valid']&p['valid'];rv=.5*(s['ret']**2+p['ret']**2);rvok=np.isfinite(rv);events=[]
 for half in [2,3]:
  e=pd.read_parquet(F/f'formation_rms{half}.parquet',filters=[('month','==',mo)]);ix=np.searchsorted(clock,e.start.to_numpy());assert np.array_equal(clock[ix],e.start);countpast=np.minimum(ix,120);e['pre_window_s']=countpast;e['pre_pair_active_pct']=100*rollsum(paired,ix)/countpast;rn=rollsum(rvok,ix);e['pre_return_pairs']=rn;e['pre_vol_bps']=np.where(rn>=20,np.sqrt(rollsum(rv,ix)/np.maximum(rn,1)),np.nan)
  for market,arr in arrays.items():
   for col,key in [('quote_usdt','quote'),('quantity_btc','q'),('buy_quantity_btc','buy'),('agg_records','count')]:e['pre_'+market+'_'+col]=rollsum(arr[key],ix)
   e['pre_'+market+'_active_pct']=100*rollsum(arr['valid'],ix)/countpast;e['pre_'+market+'_imbalance']=(2*e['pre_'+market+'_buy_quantity_btc']-e['pre_'+market+'_quantity_btc'])/e['pre_'+market+'_quantity_btc'];e['pre_'+market+'_quote_per_second']=e['pre_'+market+'_quote_usdt']/countpast
  e['pre_log_activity_ratio']=np.log((1+e.pre_perp_quote_usdt)/(1+e.pre_spot_quote_usdt));e['year']=e.day.str[:4];e['period']=np.where(e.year.astype(int)<=2022,'early','late');e['direction']=np.where(e.sign>0,'up','down');e['driver_direction']=e.driver+'__'+e.direction
  for i in np.unique(np.r_[0,len(e)-1,np.random.default_rng(813+j+half).integers(0,len(e),8)]):
   a=max(0,ix[i]-120);b=ix[i]
   for market,arr in arrays.items():
    assert np.isclose(e.iloc[i]['pre_'+market+'_quote_usdt'],np.sum(arr['quote'][a:b]),rtol=1e-7,atol=.01);assert np.isclose(e.iloc[i]['pre_'+market+'_agg_records'],np.sum(arr['count'][a:b]),atol=1e-4);checks+=2
   assert np.isclose(e.iloc[i].pre_pair_active_pct,100*np.mean(paired[a:b]));checks+=1
  e=e.set_index('event_id')
  for h in HH:
   r=pd.read_parquet(O/'outcomes'/mo/f'rms{half}_h{h}.parquet').set_index('event_id').reindex(e.index);ok=r.available.to_numpy(bool);D=e.initial_deviation_bps.to_numpy();cs=r.spot_normalized.to_numpy();cp=r.perp_normalized.to_numpy();fs=np.where(e.driver.to_numpy()=='spot_dominant',cp,cs);own=np.where(e.driver.to_numpy()=='spot_dominant',cs,cp)
   for name,val in dict(spot_norm=cs,perp_norm=cp,follow_norm=fs,initiator_norm=own,adv_norm=fs-own,total_norm=cs+cp).items():
    e[f'h{h}_{name}']=val;e[f'h{h}_{name.replace("norm","bps")}']=val*D
   e[f'h{h}_available']=ok;assert np.allclose(e[f'h{h}_total_bps'][ok],e[f'h{h}_spot_bps'][ok]+e[f'h{h}_perp_bps'][ok],atol=1e-8);checks+=1
  cols=['day','month','year','period','half','driver','direction','driver_direction','sign','initial_deviation_bps','sigma0','formation_seconds','basis0','mu0','formation_has_gap','pre_window_s','pre_pair_active_pct','pre_return_pairs','pre_vol_bps','pre_log_activity_ratio']+[c for c in e.columns if c.startswith('pre_spot_') or c.startswith('pre_perp_') or c.startswith('h') and c[1].isdigit()];_atomic_frame(e[cols].reset_index(),'to_parquet',K/f'{mo}_rms{half}.parquet', index=False)
 df=pd.DataFrame(activity);_atomic_frame(df,'to_csv',K/f'{mo}_activity.csv', index=False);eligible=pd.read_parquet(O/'features'/(mo+'.parquet'),columns=['clock','eligible2','eligible3']);days=pd.to_datetime(eligible.clock-1,unit='s',utc=True).dt.strftime('%Y-%m-%d');eligible['day']=days;_atomic_frame(eligible.groupby('day')[['eligible2','eligible3']].sum().reset_index(),'to_csv',K/f'{mo}_eligibility.csv', index=False);_atomic_text(K/f'{mo}_validation.json',json.dumps(dict(month=mo,checks=checks,history='strict [t-120,t), all calendar seconds',volatility='RMS adjacent valid pair returns;min20',quantity='BTC;notional USDT;agg_records aggregated records'),indent=2));print('PERIOD',mo,checks,flush=True)

def summarize_response(g,h,meta):
 z=g[g[f'h{h}_available']];row=dict(meta,horizon_s=h,events=len(g),available=len(z));D=z.initial_deviation_bps.to_numpy()
 for metric in ['follow','initiator','adv','total','spot','perp']:
  if metric in ['follow','initiator','adv'] and str(meta['group']).startswith('balanced'):continue
  yn=z[f'h{h}_{metric}_norm'].to_numpy();yb=z[f'h{h}_{metric}_bps'].to_numpy();row[metric+'_norm_mean']=float(np.mean(yn));row[metric+'_norm_median']=float(np.median(yn));row[metric+'_bps_mean']=float(np.mean(yb));row[metric+'_bps_median']=float(np.median(yb));row[metric+'_bps_p10']=float(np.quantile(yb,.1));row[metric+'_bps_p90']=float(np.quantile(yb,.9))
  if metric in ['adv','follow','total']:
   lo,hi=np.quantile(yn,[.005,.995]);keep=(yn>=lo)&(yn<=hi);top=np.abs(yn)>=np.quantile(abs(yn),.99);row[metric+'_norm_trimmed1pct_mean']=float(np.mean(yn[keep]));row[metric+'_top1pct_abs_mass']=float(np.sum(abs(yn[top]))/np.sum(abs(yn))) if np.sum(abs(yn)) else np.nan;row[metric+'_ratio_of_means']=float(np.mean(yb)/np.mean(D));row[metric+'_mean_bps_times_mean_invD']=float(np.mean(yb)*np.mean(1/D));row[metric+'_cov_bps_invD']=float(np.mean(yn)-np.mean(yb)*np.mean(1/D))
 return row

def aggregate():
 activity=pd.concat([pd.read_csv(K/f'{mo}_activity.csv') for mo in MONTHS],ignore_index=True);elig=pd.concat([pd.read_csv(K/f'{mo}_eligibility.csv') for mo in MONTHS]);activity=activity.merge(elig,on='day',validate='many_to_one');_atomic_frame(activity,'to_csv',Z/'daily_activity.csv', index=False);quantiles=None;populations={};dailycells=[];allresponse=[];allprofiles=[];freqcells=[]
 # Main-sample quartile boundaries are fixed across all years and applied to RMS3.
 for half in [2,3]:
  e=pd.concat([pd.read_parquet(K/f'{mo}_rms{half}.parquet') for mo in MONTHS],ignore_index=True);assert e.event_id.is_unique
  populations[str(half)]=len(e)
  if half==2:quantiles={v:np.unique(np.quantile(e[v].dropna(),[.25,.5,.75])).tolist() for v in ['initial_deviation_bps','pre_vol_bps','pre_log_activity_ratio']};_atomic_text(Z/'stratum_boundaries.json',json.dumps(quantiles,indent=2))
  for v in quantiles:e[v+'_bin']=np.where(e[v].notna(),np.searchsorted(quantiles[v],e[v]),4)
  e['cell']=e.initial_deviation_bps_bin*25+e.pre_vol_bps_bin*5+e.pre_log_activity_ratio_bin
  rolecols=[f'h{h}_{m}_{u}' for h in HH for m in ['follow','initiator','adv'] for u in ['norm','bps']];e.loc[e.driver=='balanced',rolecols]=np.nan
  _atomic_frame(e,'to_parquet',K/f'events_rms{half}.parquet', index=False)
  # Distribution profiles: all annual/group/direction combinations, plus periods.
  for timecol in ['year','period']:
   for keys,g in e.groupby([timecol,'driver','direction']):
    row=dict(half=half,time_type=timecol,time=keys[0],driver=keys[1],direction=keys[2],events=len(g))
    for v in ['initial_deviation_bps','sigma0','formation_seconds','pre_vol_bps','pre_pair_active_pct','pre_spot_quote_per_second','pre_perp_quote_per_second','pre_spot_agg_records','pre_perp_agg_records','pre_spot_imbalance','pre_perp_imbalance','pre_log_activity_ratio']:
     row[v+'_mean']=g[v].mean();row[v+'_median']=g[v].median();row[v+'_p10']=g[v].quantile(.1);row[v+'_p90']=g[v].quantile(.9)
    row['vol_feature_missing_pct']=100*g.pre_vol_bps.isna().mean();allprofiles.append(row)
   for granularity in ['driver','driver_direction']:
    for (time,group),g in e.groupby([timecol,granularity]):
     for h in HH:allresponse.append(summarize_response(g,h,dict(half=half,time_type=timecol,time=time,group=group)))
  for scope in ['all','up','down']:
   z=e if scope=='all' else e[e.direction==scope];df=z.groupby(['day','period','cell']).agg(n=('event_id','size'),perp_n=('driver',lambda s:(s=='perp_dominant').sum()),spot_n=('driver',lambda s:(s=='spot_dominant').sum())).reset_index();df['half']=half;df['scope']=scope;freqcells.append(df)
  for group,g in list(e.groupby('driver'))+list(e.groupby('driver_direction')):
   for h in HH:
    z=g[g[f'h{h}_available']].copy();cols={name:z[f'h{h}_{name}'].to_numpy() for name in ['adv_norm','adv_bps','total_norm','total_bps','follow_norm','follow_bps','initiator_norm','initiator_bps']};df=pd.DataFrame(dict(day=z.day,period=z.period,cell=z.cell,n=np.ones(len(z),int),**cols)).groupby(['day','period','cell']).sum(numeric_only=True).reset_index();df['half']=half;df['group']=group;df['horizon_s']=h;dailycells.append(df)
  # Event frequency daily, independent of future endpoint availability.
  counts=e.groupby(['day','driver','direction']).size().rename('events').reset_index();counts['half']=half;_atomic_frame(counts,'to_csv',Z/f'daily_event_counts_rms{half}.csv', index=False)
 _atomic_frame(pd.DataFrame(allprofiles),'to_csv',Z/'event_profiles.csv', index=False);_atomic_frame(pd.DataFrame(allresponse),'to_csv',Z/'response_distributions.csv', index=False);_atomic_frame(pd.concat(dailycells),'to_parquet',K/'daily_cells.parquet', index=False);_atomic_frame(pd.concat(freqcells),'to_parquet',K/'formation_cells.parquet', index=False)
 # Aggregate market activity with correct time coverage denominators.
 for timecol in ['year','month']:
  d=activity.copy();d['year']=d.day.str[:4];z=d.groupby([timecol,'market']).sum(numeric_only=True).reset_index();z['active_pct']=100*z.active_s/z.calendar_s;z['rms_return_bps']=np.sqrt(z.return_sq_sum/z.return_pairs);z['quote_per_active_second']=z.quote_usdt/z.active_s;z['quote_per_aggregate']=z.quote_usdt/z.agg_records;z['last_on_01_grid_pct']=100*z.last_on_01_grid_active/z.active_s;_atomic_frame(z,'to_csv',Z/f'{timecol}_activity.csv', index=False)
 v=[json.loads((K/f'{mo}_validation.json').read_text()) for mo in MONTHS];_atomic_text(Z/'validation.json',json.dumps(dict(status='aggregated;standardization pending',months=len(MONTHS),feature_checks=sum(x['checks'] for x in v),populations=populations,quartile_reference='RMS2 all years, same boundaries RMS3',all_events_retained=True),indent=2));print('AGGREGATED',flush=True)

def tasklist():return [('formation',d,0) for d in ['all','up','down']]+[('response',g,h) for g in ['spot_dominant','perp_dominant']+[b+'__'+d for b in ['spot_dominant','perp_dominant'] for d in ['up','down']] for h in HH]

def standardize():
 typ,group,h=tasklist()[int(os.environ['SLURM_ARRAY_TASK_ID'])];rows=[];NC=int(os.environ.get('PERIOD_NCELLS','125'));dateix={d.strftime('%Y-%m-%d'):i for i,d in enumerate(DATES)};W=np.load(R/'derived/stage1_leadlag_v1/summary/weights_b7.npy',mmap_mode='r');NBOOT=len(W)
 for half in [2,3]:
  if typ=='formation':d=pd.read_parquet(K/'formation_cells.parquet',filters=[('half','==',half),('scope','==',group)]);metrics=['perp_n','spot_n']
  else:d=pd.read_parquet(K/'daily_cells.parquet',filters=[('half','==',half),('group','==',group),('horizon_s','==',h)]);metrics=['adv_norm','adv_bps','total_norm','total_bps','follow_norm','follow_bps','initiator_norm','initiator_bps']
  dates=d.day.map(dateix).to_numpy(int);cells=d.cell.to_numpy(int);n=np.zeros((ND,NC));np.add.at(n,(dates,cells),d.n.to_numpy());Y=np.zeros((ND,NC,len(metrics)))
  for k,m in enumerate(metrics):np.add.at(Y[:,:,k],(dates,cells),d[m].to_numpy())
  period=np.array([x.year<=2022 for x in DATES]);pn=np.array([n[period].sum(0),n[~period].sum(0)]);py=np.array([Y[period].sum(0),Y[~period].sum(0)]);totaln=pn.sum(1);raw=py.sum(1)/totaln[:,None]
  for minimum in [30,100]:
   support=(pn[0]>=minimum)&(pn[1]>=minimum);weights=pn[:,support].sum(0);weights=weights/weights.sum();mup=py[:,support]/pn[:,support,None];point=(mup*weights[None,:,None]).sum(1);coverage=pn[:,support].sum(1)/totaln;diff=point[1]-point[0]
   # Fixed pooled reference distribution; paired early/late resamples use shared day weights.
   samples=np.full((NBOOT,len(metrics)),np.nan);rawdraw=np.full_like(samples,np.nan)
   if minimum==30:
    ns=n[:,support];ys=Y[:,support];fl=ys.reshape(ND,-1);daysmask=period.astype(float)
    for a in range(0,NBOOT,250):
     w=np.asarray(W[a:a+250],float);stats=[];rawstats=[]
     for pp in [daysmask,1-daysmask]:
      wp=w*pp[None,:];den=wp@ns;num=(wp@fl).reshape(len(w),support.sum(),len(metrics));good=(den>0).all(1);mean=np.divide(num,den[:,:,None],out=np.full_like(num,np.nan),where=den[:,:,None]>0);val=(mean*weights[None,:,None]).sum(1);val[~good]=np.nan;stats.append(val);rawstats.append((wp@Y.sum(1))/(wp@n.sum(1))[:,None])
     samples[a:a+len(w)]=stats[1]-stats[0];rawdraw[a:a+len(w)]=rawstats[1]-rawstats[0]
   for k,m in enumerate(metrics):
    good=np.isfinite(samples[:,k]);lo,hi=np.quantile(samples[good,k],[.025,.975]) if good.any() else (np.nan,np.nan);rrlo,rrhi=np.quantile(rawdraw[good,k],[.025,.975]) if good.any() else (np.nan,np.nan);p=(1+sum(abs(samples[good,k]-diff[k])>=abs(diff[k])))/(1+good.sum()) if good.any() else np.nan;rows.append(dict(half=half,type=typ,group=group,horizon_s=h,min_cell_n=minimum,metric=m,early_raw=raw[0,k],late_raw=raw[1,k],raw_difference=raw[1,k]-raw[0,k],raw_low95=rrlo,raw_high95=rrhi,early_standardized=point[0,k],late_standardized=point[1,k],standardized_difference=diff[k],low95=lo,high95=hi,p_centered=p,early_coverage_pct=100*coverage[0],late_coverage_pct=100*coverage[1],early_n=int(totaln[0]),late_n=int(totaln[1]),common_cells=int(support.sum()),valid_draws=int(good.sum())))
 out=K/'standardization';out.mkdir(parents=True,exist_ok=True);_atomic_frame(pd.DataFrame(rows),'to_csv',out/f'{typ}_{group}_{h}.csv', index=False);print('STANDARDIZED',typ,group,h,flush=True)

if __name__=='__main__':{'monthly':monthly,'aggregate':aggregate,'standardize':standardize}[sys.argv[1]]()
