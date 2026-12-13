"""Funding table extended with 2026 settlements and funding match for 2026 RMS2 events.
The same match function is applied to 2025 events and compared with the stored stage3_funding_v1 result."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
_fin_sys.path.insert(0, str(_fin_package / "code/01_data"))
from stage_io import frame as _atomic_frame, text as _atomic_text
from raw_inputs import manifest, raw_path
import json,zipfile,hashlib,numpy as np,pandas as pd
from pathlib import Path
R=Path(_fin_config.resolve('data', ''));D=R/'derived';J=D/'stage3_funding_v1';OUT=D/'signal_dataset_v1'/'ext2026';OUT.mkdir(parents=True,exist_ok=True)
old=pd.read_parquet(J/'funding.parquet');M=manifest();frames=[];audit=[]
for r in M:
    if r['dataset']!='binance_funding' or not r['date'].startswith('2026'):continue
    p=raw_path(r)
    with zipfile.ZipFile(p) as z:
        assert z.testzip() is None;d=pd.read_csv(z.open(z.namelist()[0]))
    d['source_month']=r['date'];frames.append(d);audit.append(dict(month=r['date'],records=len(d),sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
new=pd.concat(frames);new['funding_bps']=1e4*new.last_funding_rate
f=pd.concat([old,new],ignore_index=True).sort_values('calc_time').reset_index(drop=True)
assert f.calc_time.is_unique and np.isfinite(f.last_funding_rate).all() and (f.funding_interval_hours==8).all()
slot=f.calc_time.to_numpy()//28800000;assert np.array_equal(slot,np.arange(slot[0],slot[-1]+1))
_atomic_frame(f,'to_parquet',OUT/'funding_ext2026.parquet', index=False);_atomic_frame(pd.DataFrame(audit),'to_csv',OUT/'funding_2026_sources.csv', index=False)
def match(e):
    t=e.start.to_numpy(float)*1000;ft=f.calc_time.to_numpy();ii=np.searchsorted(ft+60000,t,side='right')-1;valid=ii>=0;safe=np.maximum(ii,0);age=(t-ft[safe])/1000;valid&=(age<=28860)
    out=pd.DataFrame(dict(event_id=e.event_id.to_numpy(),funding_valid=valid,funding_bps=np.where(valid,f.funding_bps.to_numpy()[safe],np.nan),funding_age_s=np.where(valid,age,np.nan)))
    nominal_next=(np.floor(t/28800000)+1)*28800000;out['to_settlement_s']=(nominal_next-t)/1000;out['after_settlement_s']=(t%28800000)/1000;return out
# reproduce stored 2025 match
ev=pd.read_parquet(D/'stage3_formation_v1/formation_rms2.parquet',columns=['event_id','start','month']);ev=ev[ev.month.str[:4]=='2025']
m=match(ev).set_index('event_id');ref=pd.read_parquet(J/'events_rms2.parquet',columns=['event_id','funding_valid','funding_bps','funding_age_s','to_settlement_s','after_settlement_s']).set_index('event_id').loc[m.index]
for c in m.columns:assert np.allclose(m[c].to_numpy(float),ref[c].to_numpy(float),equal_nan=True,atol=1e-9),c
e26=pd.read_parquet(D/'stage3_formation_v1/ext2026/formation_rms2.parquet',columns=['event_id','start','month']);m26=match(e26);_atomic_frame(m26,'to_parquet',OUT/'funding_match_rms2_2026.parquet', index=False)
print(json.dumps(dict(settlements_total=len(f),settlements_2026=len(new),reproduced_2025_events=len(m),events_2026=len(m26),funded_2026=int(m26.funding_valid.sum()),negative_rate_share=float((m26.funding_bps<0).mean())),indent=1))
_atomic_text(OUT/'funding_validation.json',json.dumps(dict(settlements_total=len(f),settlements_2026=len(new),reproduced_2025_events=len(m),events_2026=len(m26),funded_2026=int(m26.funding_valid.sum())),indent=1))
