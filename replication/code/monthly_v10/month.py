# Resolve all research paths through the public package configuration.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / 'config.py').is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
_fin_sys.path.insert(0, str(_fin_package.parent))
"""One task per month: both horizons, all sufficient statistics; no refit."""
import sys
import pyarrow as pa
from replication.code.monthly_v10.common import *

def main(idx,tag='',only_h=None):
    t=time.perf_counter();timing={};m=MONTHS[idx];dest=PART/(tag or 'months');dest.mkdir(parents=True,exist_ok=True)
    pa.set_cpu_count(int(os.environ.get('SLURM_CPUS_PER_TASK','2')))
    source=ROOT/('lockbox_2025' if m.startswith('2025') else 'dev')/f'{m}.parquet'
    e=pd.read_parquet(source,columns=['event_id','driver','D']);assert not e.event_id.duplicated().any()
    timing['event_read_s']=time.perf_counter()-t;daily=[];fine=[];composition=[];audits=[]
    for h in ([only_h] if only_h else [1,5]):
        th=time.perf_counter();cols=['event_id','day','month','driver','D']+[f'Y_{leg}_{scale}_{suffix}' for leg in ['cs','cp'] for scale in SCALES for suffix in ['actual','L0','FULL1s']]
        path=ROOT/'wf_v9_K5S_roll/tasks'/f'{m}_h{h}_main_preds.parquet';p=pd.read_parquet(path,columns=cols)
        assert not p.event_id.duplicated().any();assert (p.month==m).all();assert p.day.str.startswith(m).all()
        df=p.drop(columns=['driver','D']).merge(e,on='event_id',how='left',validate='one_to_one',indicator=True,sort=False)
        assert df._merge.eq('both').all() and df[['driver','D']].notna().all().all()
        assert np.array_equal(df.event_id,p.event_id);assert np.array_equal(df.driver,p.driver);assert np.array_equal(df.D,p.D)
        assert df.driver.isin(['spot_dominant','perp_dominant','balanced']).all();assert np.isfinite(df.D).all()
        audits.append(dict(month=m,horizon=h,n=len(df),matched=len(df),missing=0,duplicates=0,driver_mismatches=0,D_mismatches=0,input=str(path),events=str(source)))
        for d in ['spot_dominant','perp_dominant','balanced']:
            ss=df.loc[df.driver==d]
            composition.append(dict(month=m,horizon=h,driver=d,n=len(ss),share=len(ss)/len(df),month_n=len(df),D_lt1_n=int((df.D<1).sum()),D_lt1_share=float((df.D<1).mean()),driver_D_lt1_n=int((ss.D<1).sum())))
        for cell in [c for c in CELLS if c['horizon']==h]:
            d,b,r,s=[cell[k] for k in ['driver','D_bin','role','scale']]
            mask=df.driver.ne('balanced') if d=='combined' else df.driver.eq(d)
            if b=='<1':mask &= df.D.lt(1)
            elif b=='>=1':mask &= df.D.ge(1)
            sub=df.loc[mask];spot=sub.driver.eq('spot_dominant').to_numpy();cs=(spot if r=='leader' else ~spot)
            vals={suffix:np.where(cs,sub[f'Y_cs_{s}_{suffix}'].to_numpy(),sub[f'Y_cp_{s}_{suffix}'].to_numpy()) for suffix in ['actual','L0','FULL1s']}
            se=squared(vals['actual'],vals['FULL1s']);st=squared(vals['actual'],vals['L0']);assert np.isfinite(se).all() and np.isfinite(st).all()
            tmp=pd.DataFrame(dict(day=sub.day.to_numpy(),n=np.ones(len(sub),dtype='int64'),sse=se,l0_sse=st)).groupby('day',sort=True).sum().reset_index()
            for row in tmp.to_dict('records'):daily.append(dict(month=m,**cell,**row))
        # Fine-bin sufficient statistics recreate old stratified cells exactly.
        bins=np.searchsorted([.5,1,2,4],df.D.to_numpy(),side='right')
        for period in PERIODS:
            pm=periodmask(df.day,period)
            for driver in ['spot_dominant','perp_dominant']:
                for b,label in enumerate(['<0.5','0.5–1','1–2','2–4','≥4']):
                    ss=df.loc[pm & df.driver.eq(driver) & (bins==b)]
                    for leg in ['cs','cp']:
                        for s in SCALES:
                            target=f'Y_{leg}_{s}';y=ss[target+'_actual'].to_numpy()
                            fine.append(dict(month=m,period=period,horizon=h,driver=driver,D_bin=label,target=target,n=len(ss),sse=squared(y,ss[target+'_FULL1s'].to_numpy()).sum(),l0_sse=squared(y,ss[target+'_L0'].to_numpy()).sum()))
        timing[f'h{h}_s']=time.perf_counter()-th
    put(daily,dest/f'{m}_daily.parquet');put(fine,dest/f'{m}_fine.csv');put(composition,dest/f'{m}_composition.csv')
    timing.update(total_s=time.perf_counter()-t,peak_rss_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,cpus=int(os.environ.get('SLURM_CPUS_PER_TASK','2')))
    js(dict(timing=timing,merge_audit=audits),dest/f'{m}_audit.json')
    print(json.dumps(timing),flush=True)
if __name__=='__main__':main(int(sys.argv[1]),sys.argv[2] if len(sys.argv)>2 else '',int(sys.argv[3]) if len(sys.argv)>3 else None)
