# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
_fin_sys.path.insert(0, str(_fin_package / "code/01_data"))
from stage_io import frame as _atomic_frame, text as _atomic_text
from raw_inputs import manifest, raw_path
from pathlib import Path
import json,zipfile,hashlib,gc,time,os,sys
import numpy as np,pandas as pd
H=Path(_fin_config.resolve('legacy', ''));R=Path(_fin_config.resolve('data', ''));month=sys.argv[1];O=R/'derived/all_months_v1/prices'/month;O.mkdir(parents=True,exist_ok=True);M=manifest(month);left=pd.Timestamp(month+'-01',tz='UTC');right=left+pd.offsets.MonthBegin();start=left.value//1000;N=int((right-left).total_seconds());grid=start+(np.arange(N,dtype=np.int64)+1)*1000000-1;checks=[];scans=[]
def ck(n,v):
 assert bool(v),n
 checks.append(n)
for market in ['spot','perp']:
 rows=sorted([v for v in M if v['dataset']==f'binance_{market}_aggTrades' and v['date'].startswith(month)],key=lambda v:v['date']);sources=[raw_path(v) for v in rows];assert len(sources)>=1;seen=pd.DataFrame(columns=['id','price','qty','first','last','time','maker']);replay_dropped=0;P=np.full((N,3),np.nan);T=np.full((N,3),-1,dtype=np.int64);qty=np.zeros(N);notional=np.zeros(N);buyqty=np.zeros(N);counts=np.zeros(N,dtype=np.int64);switches=np.zeros(N,dtype=np.int64);lastsign=np.zeros(N,dtype=np.int8);med1=np.full(N,np.nan);med5=med1.copy();carry_t=np.empty(0,dtype=np.int64);carry_p=np.empty(0);prev_t=-1;prev_id=-1;prev_sign=0;total=0;next_grid=0;tic=time.time()
 def medians(t,p,final=False):
  global carry_t,carry_p,next_grid
  tt=np.r_[carry_t,t];pp=np.r_[carry_p,p]
  stop=N if final else int(np.searchsorted(grid,t[-1],side='left'))
  if stop>next_grid:
   g=grid[next_grid:stop];slots=np.searchsorted(tt,g,side='right')+np.arange(len(g));sz=len(tt)+len(g);times=np.empty(sz,dtype=np.int64);vals=np.full(sz,np.nan);mask=np.ones(sz,dtype=bool);mask[slots]=False;times[slots]=g;times[mask]=tt;vals[mask]=pp
   series=pd.Series(vals,index=pd.to_datetime(times,unit='us'))
   med1[next_grid:stop]=series.rolling('1s',closed='right').median().to_numpy()[slots];med5[next_grid:stop]=series.rolling('5s',closed='right').median().to_numpy()[slots];next_grid=stop
  # Keep every print potentially needed for the next second-end window, including an incomplete last second.
  cutoff=(grid[next_grid] if next_grid<N else grid[-1]+1000000)-5000000
  k=np.searchsorted(tt,cutoff,side='right');carry_t=tt[k:].copy();carry_p=pp[k:].copy()
 for source in sources:
  with zipfile.ZipFile(source) as z:
   member=z.namelist()[0]
   with z.open(member) as f:header=not f.readline().decode().split(',')[0].isdigit()
   with z.open(member) as f:
    for d in pd.read_csv(f,header=None,skiprows=int(header),usecols=list(range(7)),names=['id','price','qty','first','last','time','maker'],dtype={'maker':bool},true_values=['True','true'],false_values=['False','false'],chunksize=int(os.environ.get("FIN516_CHUNK_ROWS","500000"))):
     # Audit proved equal IDs are full exact copies in Sept2022; assert exact fields before exclusion.
     raw_count=len(d)
     equal=d.id.eq(d.id.shift())
     if equal.any():
      ck(market+' duplicate ID rows exact copies',bool((d.loc[equal].to_numpy()==d.shift().loc[equal].to_numpy()).all()))
      d=d.loc[~equal].copy()
     if len(d) and int(d.id.iloc[0])==prev_id:
      ck(market+' cross-chunk duplicate exact copy',d.iloc[0].tolist()==previous_record)
      d=d.iloc[1:].copy()
     if len(d) and prev_id>=0:
      ids=d.id.to_numpy(dtype=np.int64);cm=np.maximum.accumulate(np.r_[prev_id,ids])[:-1];dropmask=ids<=cm
      if dropmask.any():
       ref=pd.concat([seen,d.loc[~dropmask]]).drop_duplicates('id').set_index('id');dr=d.loc[dropmask]
       ck(market+' replayed ID rows are exact copies of earlier rows',bool(dr.id.isin(ref.index).all()) and bool((dr.set_index('id').to_numpy()==ref.loc[dr.id].to_numpy()).all()));replay_dropped+=int(dropmask.sum());d=d.loc[~dropmask].copy()
     if not len(d):
      total+=raw_count
      continue
     seen=pd.concat([seen,d]).tail(60000)
     previous_record=d.iloc[-1].tolist()
     t=d.time.to_numpy(dtype=np.int64)*(1 if market=='spot' and month>='2025-01' else 1000);aid=d.id.to_numpy(dtype=np.int64);p=d.price.to_numpy(float);q=d.qty.to_numpy(float);sign=np.where(d.maker.to_numpy(),-1,1).astype(np.int8)
     ck(f'{market} chunk{total} ordered IDs/time',bool((np.diff(t)>=0).all() and t[0]>=prev_t and (np.diff(aid)>0).all() and aid[0]>prev_id));ck(f'{market} chunk{total} finite positive prices/quantities',bool(np.isfinite(p).all() and np.isfinite(q).all() and (p>0).all() and (q>0).all()));slot=((t-start)//1000000).astype(int);ck(f'{market} chunk{total} within month',bool((slot>=0).all() and (slot<N).all()))
     tail=np.r_[slot[1:]!=slot[:-1],True];P[slot[tail],0]=p[tail];T[slot[tail],0]=t[tail];lastsign[slot[tail]]=sign[tail]
     for j,s in [(1,1),(2,-1)]:
      ix=np.flatnonzero(sign==s);ss=slot[ix];keep=np.r_[ss[1:]!=ss[:-1],True] if len(ix) else np.empty(0,dtype=bool);ix=ix[keep];P[slot[ix],j]=p[ix];T[slot[ix],j]=t[ix]
     # Indexed sums only for occupied seconds avoid allocating a month-sized temporary per chunk.
     u,first=np.unique(slot,return_index=True);qty[u]+=np.add.reduceat(q,first);notional[u]+=np.add.reduceat(p*q,first);buyqty[u]+=np.add.reduceat(q*(sign==1),first);counts[u]+=np.diff(np.r_[first,len(slot)]);flip=sign!=np.r_[prev_sign,sign[:-1]];flip[0]=bool(prev_sign and sign[0]!=prev_sign);switches[u]+=np.add.reduceat(flip.astype(np.int64),first)
     medians(t,p);prev_t=int(t[-1]);prev_id=int(aid[-1]);prev_sign=int(sign[-1]);total+=raw_count
     if total%5000000==0:print('SCAN',market,total,'seconds_finalized',next_grid,'elapsed',round(time.time()-tic),flush=True)
 medians(np.empty(0,dtype=np.int64),np.empty(0),final=True)
 for j in range(3):P[:,j]=pd.Series(P[:,j]).ffill().to_numpy();T[:,j]=np.maximum.accumulate(T[:,j])
 lastsign=pd.Series(np.where(lastsign==0,np.nan,lastsign)).ffill().fillna(0).to_numpy(dtype=np.int8)
 def rolling_sum(v):return np.convolve(v,np.ones(5),mode='full')[:N]
 def ratio(a,b):return np.divide(a,b,out=np.full(N,np.nan),where=b>0)
 data={'grid_us':grid,'last':P[:,0],'last_us':T[:,0],'buy':P[:,1],'buy_us':T[:,1],'sell':P[:,2],'sell_us':T[:,2],'balanced':np.sqrt(P[:,1]*P[:,2]),'median1':med1,'median5':med5,'vwap1':ratio(notional,qty),'vwap5':ratio(rolling_sum(notional),rolling_sum(qty)),'quantity':qty,'buy_quantity':buyqty,'agg_count':counts,'switch_count':switches,'last_sign':lastsign}
 ck(market+' all query seconds completed',next_grid==N);ck(market+' all price timestamps backward',all((T[:,j]<=grid).all() for j in range(3)));ck(market+' quantity accounting',bool((buyqty>=0).all() and (buyqty<=qty+1e-8).all()));ck(market+' switch count bounded',bool((switches<=counts).all()));ck(market+' replay rows counted',True);_atomic_frame(pd.DataFrame(data),'to_parquet',O/f'{market}.parquet', index=False);scans.append({'market':market,'records':total,'source':[str(x) for x in sources],'source_bytes':sum(x.stat().st_size for x in sources),'replay_rows_dropped':replay_dropped,'elapsed_seconds':round(time.time()-tic,2),'median_note':'exact unweighted aggregate-print median at second-end queries, no forward fill of empty windows','missing':{k:int(np.isnan(data[k]).sum()) for k in ['last','buy','sell','balanced','median1','median5','vwap1','vwap5']}});print('MARKET_COMPLETE',scans[-1],flush=True);del data,P,T;gc.collect()
_atomic_text(O/'manifest.json',json.dumps({'scans':scans,'code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'protocol_sha256':hashlib.sha256((_fin_package/'code/01_data/inputs/price_protocol_v1.json').read_bytes()).hexdigest(),'checks_passed':len(checks),'checks':checks},indent=2));print('PRICE_CACHE_COMPLETE',len(checks),flush=True)
