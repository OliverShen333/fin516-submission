"""Independent scalar checks; no shared endpoint implementation."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import analytic as _parity
import sys,json
from pathlib import Path
import numpy as np,pandas as pd
sys.path.insert(0,_fin_config.resolve('repo', 'code/oos2026'))
from safety import ROOT,BASE,months_between,validate
O=ROOT/'wf_v30_oos2026';R=BASE/'results/2026-12-06_oos2026_run'
rows=[]
for mo in months_between('2025-02','2025-11'):
    for K in [1,5]:
        a=pd.read_parquet(O/'lags'/f'K{K}'/(mo+'.parquet'));b=pd.read_parquet(ROOT/'lags_v4'/f'K{K}'/(mo+'.parquet'))
        assert list(a)==list(b) and a.shape==b.shape
        for col in a:
            x=a[col].to_numpy();y=b[col].to_numpy();ok=bool(_parity.close(y,x,column=col).all()) if x.dtype.kind in 'f' else np.array_equal(x,y)
            err=float(np.nanmax(abs(x-y))) if x.dtype.kind in 'fi' else 0.
            rows.append(dict(month=mo,K=K,column=col,n=len(x),max_abs_error=err,passed=ok))
pd.DataFrame(rows).to_csv(R/'tables/lag_2025_exact_reconciliation.csv',index=False)
assert all(r['passed'] for r in rows)
rows=[]
months=months_between('2025-01','2026-11');price=ROOT.parent/'stage2_rms_full_v1/features'
for mo in months_between('2026-01','2026-11'):
    i=months.index(mo);q=pd.read_parquet(O/'lags/K5'/(mo+'.parquet'));q1=pd.read_parquet(O/'lags/K1'/(mo+'.parquet'))
    e=pd.read_parquet(ROOT/'lockbox_2026'/(mo+'.parquet'),columns=['event_id','start'])
    needed=months[max(0,i-1):min(len(months),i+2)];validate('oos2026',needed)
    frames=[]
    for m in needed:
        f=pd.read_parquet(price/(m+'.parquet'),columns=['clock','spot','perp'])
        frames.append(f.tail(320) if m<mo else f.head(60) if m>mo else f)
    p=pd.concat(frames,ignore_index=True);lookup={int(t):j for j,t in enumerate(p.clock)}
    log=np.log(p[['spot','perp']].to_numpy())*1e4
    rng=np.random.default_rng(20261206+i)
    sample=sorted(set(rng.choice(len(e),min(200,len(e)),replace=False).tolist()+[0,len(e)-1]))
    for j in sample:
        t=int(e.start.iloc[j]);assert q.event_id.iloc[j]==q1.event_id.iloc[j]==e.event_id.iloc[j]
        for h in [1,5,10,30,60]:
            endpoint=[];ages=[]
            for offset in [-5,-4,-3,-2,-1,0,1]:
                at=t+offset*h;vals=[];aa=[]
                for market in [0,1]:
                    if at not in lookup:vals.append(np.nan);aa.append(32767);continue
                    pos=lookup[at];initial=pos
                    while pos>=0 and not np.isfinite(log[pos,market]):pos-=1
                    vals.append(log[pos,market] if pos>=0 else np.nan);aa.append(initial-pos if pos>=0 else 32767)
                endpoint.append(vals);ages.append(aa)
            for K,frame in [(5,q),(1,q1)]:
                want=all(age<=K for aa in ages[:5] for age in aa)
                ok=bool(frame[f'hist_ok_h{h}'].iloc[j])==want
                errors=[]
                for market,leg in enumerate('sp'):
                    for lag in [1,2,3,4,5]:
                        at=5-lag;val=endpoint[at+1][market]-endpoint[at][market];actual=frame[f'{leg}{lag}_h{h}'].iloc[j]
                        errors.append(0. if np.isnan(val) and np.isnan(actual) else abs(val-actual))
                    val=endpoint[6][market]-endpoint[5][market];actual=frame[f'y{leg}_h{h}'].iloc[j]
                    errors.append(0. if np.isnan(val) and np.isnan(actual) else abs(val-actual))
                    expected_age=min(32767,max(a[market] for a in ages[:5]))
                    ok &= frame[f'age_max_{leg}_h{h}'].iloc[j]==expected_age
                    ok &= frame[f'tage_{leg}_h{h}'].iloc[j]==min(32767,ages[6][market])
                    ok &= bool(frame[f'tzero_{leg}_h{h}'].iloc[j])==(t+h in lookup and ages[6][market]==h)
                err=max(errors);rows.append(dict(month=mo,event_id=e.event_id.iloc[j],h=h,K=K,max_abs_error=err,passed=bool(ok and err<=1e-9)))
pd.DataFrame(rows).to_csv(R/'tables/lag_2026_independent_checks.csv',index=False)
assert all(r['passed'] for r in rows)
print('LAG_VALIDATION_PASS',len(rows),flush=True)
