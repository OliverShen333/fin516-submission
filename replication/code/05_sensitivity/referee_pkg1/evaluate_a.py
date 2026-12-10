# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
from common_ref import *

def array(d,role,scale,model=None):
    suf='_actual' if model is None else '__'+model
    cs=d[f'Y_cs_{scale}'+suf].to_numpy(float);cp=d[f'Y_cp_{scale}'+suf].to_numpy(float)
    if role=='CS':return cs
    if role=='CP':return cp
    spot=d.driver.to_numpy()=='spot_dominant'
    return np.where(spot if role=='leading' else ~spot,cs,cp)

def cell(d,period,driver,role,scale):
    y=array(d,role,scale); xs=[array(d,role,scale,m) for m in MODELS]
    sums=[daily12(d,y,x) for x in xs];pts=np.array([vals(a.sum(0)) for a in sums])
    const=[np.ptp(x)==0 for x in xs]
    for j,c in enumerate(const):
        if c:pts[j,:2]=np.nan
    packed=np.column_stack(sums)
    bs=np.concatenate([np.stack([vals(v[:,12*j:12*(j+1)]) for j in range(len(MODELS))],axis=1) for v in boot(packed,20261554)])
    for j,c in enumerate(const):
        if c:bs[:,j,:2]=np.nan
    ci=np.nanquantile(bs,[.025,.975],axis=0);rows=[]
    for j,m in enumerate(MODELS):
        row=dict(model=m,scale=scale,role=role,period=period,upstream_period=OLD_PERIOD.get(period,'pilot'),driver=driver,month='ALL',horizon=5,n=len(d),days=d.day.nunique(),seed=20261554,reps=9999,block_days=7,ic_constant_prediction=const[j])
        for z,key in enumerate(['ic','rank_ic','r2_centered']):
            row[key]=pts[j,z];row[key+'_lo']=ci[0,j,z];row[key+'_hi']=ci[1,j,z]
        for base in ['O23','T23']:
            b=MODELS.index(base);dd=bs[:,j,0]-bs[:,b,0];lo,hi=np.nanquantile(dd,[.025,.975])
            row['vs'+base+'_ic']=pts[j,0]-pts[b,0];row['vs'+base+'_ic_lo']=lo;row['vs'+base+'_ic_hi']=hi
        rows.append(row)
    return rows

def main(pilot=False):
    assert_job();k=int(os.environ.get('SLURM_ARRAY_TASK_ID',0));rows=[]
    scopes=[(p,drv) for p in PERIODS for drv in ['combined','spot_dominant','perp_dominant']]
    chosen=[('PILOT','combined')] if pilot else scopes[k::8]
    for period,driver in chosen:
        a,b=PERIODS.get(period,('2021-01-01','2021-02-01'))
        months=['2021-01'] if pilot else [m for m in MONTHS if a[:7]<=m<=b[:7]]
        d=pd.concat([pd.read_parquet(WORK/'predictions'/f'{m}.parquet') for m in months],ignore_index=True)
        mask=(d.day.astype(str)>=a)&(d.day.astype(str)<b)&d.driver.isin(['spot_dominant','perp_dominant'])
        if driver!='combined':mask&=d.driver==driver
        d=d[mask].reset_index(drop=True)
        for role in (['following'] if pilot else ['following','leading','CS','CP']):
            for scale in ['bps','norm']:
                rows+=cell(d,period,driver,role,scale)
        print('A_SCOPE',period,driver,len(d),flush=True)
    save(pd.DataFrame(rows),WORK/'parts'/('A_pilot.csv' if pilot else f'A_{k}.csv'))
    if pilot:
        # Independent exact upstream stream on the same pilot sample.
        import eval_mlp as old
        checks=[]
        for scale in ['bps','norm']:
            y=array(d,'following',scale)
            for m in ['O23','T23']:
                x=array(d,'following',scale,m);aa=daily12(d,y,x)
                exact=np.concatenate([vals(v) for v in old.boot(aa,5,7)])
                ci=np.nanquantile(exact,[.025,.975],axis=0)
                got=next(r for r in rows if r['scale']==scale and r['model']==m)
                for j,key in enumerate(['ic','rank_ic','r2_centered']):
                    for z,suf in enumerate(['_lo','_hi']):
                        err=abs(got[key+suf]-ci[z,j]);checks.append(dict(scale=scale,model=m,metric=key+suf,max_error=err,passed=err<1e-9))
        save(pd.DataFrame(checks),WORK/'parts'/'A_pilot_bootstrap_reconciliation.csv')
        assert all(c['passed'] for c in checks)

if __name__=='__main__':main('--pilot' in sys.argv)
