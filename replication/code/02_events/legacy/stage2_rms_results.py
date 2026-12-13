# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
_fin_sys.path.insert(0, str(_fin_package / "code/01_data"))
from stage_io import frame as _atomic_frame, text as _atomic_text
from stage2_rms_full import *
from scipy import sparse
DATES=pd.date_range('2020-01-01','2025-12-31');ND=len(DATES);SPECS=[(2,1),(2,7),(2,14),(3,7)]
def aggregate():
 monthly=pd.concat([pd.read_csv(O/'outcomes'/mo/'summary.csv') for mo in MONTHS]);_atomic_frame(monthly,'to_csv',P/'monthly_responses.csv', index=False);daily=pd.concat([pd.read_parquet(O/'outcomes'/mo/'daily_sums.parquet') for mo in MONTHS]);_atomic_frame(daily,'to_parquet',O/'daily_sums.parquet', index=False);year=daily.assign(year=daily.day.str[:4]).groupby(['year','half','horizon_s','group']).sum(numeric_only=True).reset_index()
 for name in METRICS:year[name]=year[name]/year.available
 _atomic_frame(year,'to_csv',P/'annual_responses.csv', index=False)
 feature=[json.loads((O/'features'/(mo+'_validation.json')).read_text()) for mo in MONTHS];f=pd.DataFrame([{k:v for k,v in x.items() if k!='status_counts'} for x in feature]);state=pd.read_csv(O/'catalogue_monthly_state.csv');freq=state.merge(f,on='month');freq['eligible']=np.where(freq.half==2,freq.eligible2,freq.eligible3);freq['abnormal_points']=np.where(freq.half==2,freq.abnormal2,freq.abnormal3);freq['events_per_eligible_hour']=freq.opened/(freq.eligible/3600);freq['abnormal_pct_eligible']=100*freq.abnormal_points/freq.eligible;_atomic_frame(freq,'to_csv',P/'frequency_monthly.csv', index=False)
 total=freq.groupby('half').sum(numeric_only=True).reset_index();total['events_per_eligible_hour']=total.opened/(total.eligible/3600);total['abnormal_pct_eligible']=100*total.abnormal_points/total.eligible;total['eligible_pct_calendar']=100*total.eligible/total.calendar_n;total['eligible_pct_observed']=100*total.eligible/total.raw_pair_available;_atomic_frame(total,'to_csv',P/'frequency_total.csv', index=False)
 for half in [2,3]:
  z=daily[(daily.half==half)&(daily.group=='all')];idx=pd.MultiIndex.from_product([DATES.strftime('%Y-%m-%d'),HORIZONS],names=['day','horizon_s']);z=z.set_index(['day','horizon_s']).reindex(idx,fill_value=0);arr=z[['catalogue','available']+METRICS].to_numpy().reshape(ND,len(HORIZONS),-1);np.save(O/f'daily_rms{half}.npy',arr)
  eventsall=[];counts=[]
  for mo in MONTHS:
   e=pd.read_parquet(O/'outcomes'/mo/f'events_rms{half}.parquet');counts.append(dict(month=mo,half=half,events=len(e),positive=int((e.sign>0).sum()),negative=int((e.sign<0).sum()),closed_repair=int((e.end_code==1).sum()),closed_reset=int((e.end_code==2).sum()),closed_administrative=int((e.end_code==3).sum()),any_path_gap=int((e.first_gap>=0).sum()),crossed_month_at_close=int((pd.to_datetime(e.start-1,unit='s',utc=True).dt.strftime('%Y-%m')!=pd.to_datetime(e.end-1,unit='s',utc=True).dt.strftime('%Y-%m')).sum())))
   if len(e):eventsall.append(e[['start','mu0','sigma0','basis0','sign','duration_observed']].sample(min(100,len(e)),random_state=20261128))
  _atomic_frame(pd.DataFrame(counts),'to_csv',P/f'catalogue_counts_rms{half}.csv', index=False);sample=pd.concat(eventsall);_atomic_frame(sample,'to_csv',P/f'catalogue_qc_sample_rms{half}.csv', index=False);assert sum(x['events'] for x in counts)==int(total[total.half==half].opened.iloc[0])
 _atomic_text(O/'aggregate_validation.json',json.dumps(dict(feature_checks=sum(x['scalar_checks'] for x in feature),outcome_checks=sum(json.loads((O/'outcomes'/mo/'validation.json').read_text())['checks'] for mo in MONTHS),months=72,calendar_seconds=int(f.calendar_n.sum()),counts_reconciled=True),indent=2));print(total.to_string(index=False),flush=True)

def infer():
 half,block=SPECS[int(os.environ['SLURM_ARRAY_TASK_ID'])];v=np.load(O/f'daily_rms{half}.npy');flat=v[:,:,2:].reshape(ND,-1);count=v[:,:,1];tot=v.sum(0);point=np.divide(tot[:,2:],tot[:,1,None],out=np.full_like(tot[:,2:],np.nan),where=tot[:,1,None]>0);W=np.load(R/f'derived/stage1_leadlag_v1/summary/weights_b{block}.npy',mmap_mode='r');surv=pd.concat([pd.read_parquet(O/'outcomes'/mo/f'survival_rms{half}.parquet') for mo in MONTHS]);day=pd.to_datetime(surv.day).map({d:i for i,d in enumerate(DATES)}).to_numpy(int);dur=surv.duration.to_numpy(int);hit=surv.hit.to_numpy(bool);C=sparse.coo_matrix((np.ones(len(surv)),(day,dur)),shape=(ND,3601)).tocsr();F=sparse.coo_matrix((hit.astype(float),(day,dur)),shape=(ND,3601)).tocsr()
 def km(c,f):
  risk=np.cumsum(c[:,::-1],axis=1)[:,::-1];haz=np.divide(f,risk,out=np.zeros_like(f),where=risk>0);return 1-np.cumprod(1-haz,axis=1)
 pc=km(np.asarray(C.sum(0)),np.asarray(F.sum(0)))[0];draw=np.empty((len(W),len(HORIZONS),len(METRICS)));passdraw=np.empty((len(W),len(HORIZONS)))
 for a in range(0,len(W),250):
  w=np.asarray(W[a:a+250],float);num=(w@flat).reshape(len(w),len(HORIZONS),len(METRICS));den=w@count;draw[a:a+len(w)]=np.divide(num,den[:,:,None],out=np.full_like(num,np.nan),where=den[:,:,None]>0);c=C.T.dot(w.T).T;f=F.T.dot(w.T).T;passdraw[a:a+len(w)]=km(c,f)[:,HORIZONS]
 rows=[]
 for j,h in enumerate(HORIZONS):
  for k,m in enumerate(METRICS):
   vals=draw[:,j,k];good=np.isfinite(vals);lo,hi=np.quantile(vals[good],[.025,.975]);p=(1+np.sum(abs(vals[good]-point[j,k])>=abs(point[j,k])))/(1+good.sum());rows.append(dict(half=half,block_days=block,horizon_s=int(h),metric=m,point=point[j,k],low95=lo,high95=hi,p_centered=p,denominator=int(tot[j,1]),catalogue_N=int(tot[j,0]),valid_draws=int(good.sum())))
  lo,hi=np.quantile(passdraw[:,j],[.025,.975]);rows.append(dict(half=half,block_days=block,horizon_s=int(h),metric='strict_KM_repair_probability',point=pc[h],low95=lo,high95=hi,p_centered=np.nan,denominator=len(surv),catalogue_N=len(surv),valid_draws=len(W)))
 result=pd.DataFrame(rows);mask=result.metric=='difference_normalized';p=result.loc[mask,'p_centered'].to_numpy();idx=np.argsort(p);q=np.maximum.accumulate((len(p)-np.arange(len(p)))*p[idx]);adj=np.empty(len(p));adj[idx]=np.minimum(1,q);result.loc[mask,'p_holm12']=adj;_atomic_frame(result,'to_csv',O/'inference'/f'rms{half}_b{block}.csv', index=False)
 if block==7:
  _atomic_frame(pd.DataFrame(dict(seconds=np.arange(3601),repair_probability=pc)),'to_csv',P/f'first_passage_rms{half}.csv', index=False);mid=np.flatnonzero(pc>=.5);summary=dict(half=half,events=len(surv),repairs_before_gap=int(hit.sum()),price_gap_censored=int(surv.reason.eq('price_gap').sum()),administrative=int(surv.reason.eq('administrative').sum()),median_seconds=int(mid[0]) if len(mid) else None);_atomic_text(P/f'first_passage_summary_rms{half}.json',json.dumps(summary,indent=2));np.save(O/'inference'/f'rms{half}_draws_b7.npy',draw)
 print('INFER DONE',half,block,len(surv),flush=True)

if __name__=='__main__':{'aggregate':aggregate,'infer':infer}[sys.argv[1]]()
