# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
from common import *
import resource
import tempfile
PRICE_ROOT=Path(_fin_config.resolve('data', 'derived/stage2_rms_full_v1/features'))
def atomic_cache(frame,destination):
 destination.parent.mkdir(parents=True,exist_ok=True)
 fd,tmp=tempfile.mkstemp(prefix='.'+destination.name+'.',suffix='.tmp',dir=destination.parent);os.close(fd)
 try:
  frame.to_parquet(tmp,index=False,compression='zstd');os.replace(tmp,destination)
 finally:
  if Path(tmp).exists():Path(tmp).unlink()
def main(k,months=None,output=None,loader=None,price_root=None,extension=False):
 calendar=DEV_MONTHS if months is None else months
 output_root=OUT if output is None else output
 prices_root=PRICE_ROOT if price_root is None else price_root
 t0=time.perf_counter();mo=calendar[k]
 if not extension:assert '2020-01'<=mo<='2025-12'
 dest=output_root/'cache'/f'{mo}.parquet';assert not dest.exists()
 e=(load if loader is None else loader)([mo],'build_'+mo);raw_end=e.attrs['raw_month_ends'][mo]
 x=build(e,False,1)[FULL];q=e[['event_id','month','day','start','sign','driver','D']].copy()
 for c in FULL:
  if c not in q:q[c]=x[c].to_numpy()
 paths=[prices_root/f'{mo}.parquet'];f=pd.read_parquet(paths[0],columns=['clock','spot','perp'])
 if k+1<len(calendar):
  paths.append(prices_root/f'{calendar[k+1]}.parquet')
  nxt=pd.read_parquet(paths[-1],columns=['clock','spot','perp'],filters=[('clock','<=',int(f.clock.iloc[-1])+7)])
  f=pd.concat([f,nxt],ignore_index=True)
 if not extension:assert all(not p.name.startswith('2026-') for p in paths)
 clock=f.clock.to_numpy();prices=f[['spot','perp']].to_numpy();assert (np.diff(clock)==1).all()
 ix=np.searchsorted(clock,e.start.to_numpy());assert np.array_equal(clock[ix],e.start.to_numpy())
 valid=np.isfinite(prices)&(prices>0);last=np.maximum.accumulate(np.where(valid,np.arange(len(clock))[:,None],-1),axis=0)
 lp=np.log(prices)*1e4;checks=[];counts=[];examples=[]
 for h in [1,5]:
  old=targets(e,h)
  for L in [0,1,2]:
   en=ix+L;ex=en+h;inside=ex<len(clock);se=en.clip(0,len(clock)-1);sx=ex.clip(0,len(clock)-1)
   sources=last[sx];ok=inside&valid[se].all(1)&(sources>=se[:,None]).all(1)
   ent=prices[se];end=prices[sources.clip(0),np.arange(2)];r=(end-ent)/ent;sg=e.sign.to_numpy()
   assert (clock[se[inside]]==e.start.to_numpy()[inside]+L).all()
   assert (sources[ok]>=en[ok,None]).all() and (sources[ok]<=ex[ok,None]).all()
   for j,leg in enumerate(['cs','cp']):
    direction=sg*(1 if j==0 else -1)
    simple=direction*r[:,j]*1e4;log=direction*(lp[sources[:,j].clip(0),j]-lp[se,j]);simple[~ok]=np.nan;log[~ok]=np.nan
    q[f'y_{L}_{h}_{leg}']=log;q[f's_{L}_{h}_{leg}']=simple
    if L==0:
     ref=old[f'Y_{leg}_bps'];conversion=direction*(r[:,j]-np.log1p(r[:,j]))*1e4
     for name,err in [('L0_log_target',np.nanmax(abs(log-ref))),('L0_simple_target_original',np.nanmax(abs(simple-ref))),('simple_log_conversion',np.nanmax(abs(simple-ref-conversion)))]:
      checks.append(dict(month=mo,h=h,leg=leg,check=name,max_abs_error=float(err),passed=bool(err<1e-9)))
   q[f'g_L{L}_h{h}']=q[f's_{L}_{h}_cs']+q[f's_{L}_{h}_cp']
   q[f'no_entry_L{L}_h{h}']=inside&~valid[se].all(1);q[f'boundary_L{L}_h{h}']=~inside
   counts.append(dict(month=mo,h=h,L=L,n=len(e),valid=int(ok.sum()),no_entry=int((inside&~valid[se].all(1)).sum()),boundary=int((~inside).sum())))
   for sign in [-1,1]:
    ids=np.flatnonzero(ok&(sg==sign))
    if len(ids):
     j=int(ids[0]);end_naive=[]
     for leg in range(2):
      pos=int(ex[j])
      while pos>=en[j] and not valid[pos,leg]:pos-=1
      end_naive.append(float(prices[pos,leg]))
     naive=sign*((end_naive[0]-ent[j,0])/ent[j,0]-(end_naive[1]-ent[j,1])/ent[j,1])*1e4
     error=abs(naive-q[f'g_L{L}_h{h}'].iloc[j]);assert error<1e-9
     examples.append(dict(month=mo,L=L,h=h,sign=sign,event_id=e.event_id.iloc[j],entry=int(clock[en[j]]),endpoint=int(clock[ex[j]]),source_s=int(clock[sources[j,0]]),source_p=int(clock[sources[j,1]]),s_entry=ent[j,0],p_entry=ent[j,1],s_exit=end_naive[0],p_exit=end_naive[1],naive=naive,error=error))
 atomic_cache(q,dest)
 write_json(output_root/'checks'/f'build_{mo}.json',dict(raw_end=int(raw_end),checks=checks,counts=counts,examples=examples,price_paths=[str(p) for p in paths],feature_source_max='t',entry_exact=True,exit_causal=True,seconds=time.perf_counter()-t0,rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024))
 print('BUILD',mo,len(e),time.perf_counter()-t0,flush=True)
if __name__=='__main__':main(int(sys.argv[1]) if len(sys.argv)>1 else int(os.environ['SLURM_ARRAY_TASK_ID']))
