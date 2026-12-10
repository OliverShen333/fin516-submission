"""Verify every sub-modal-tick pair against raw decimal strings on Slurm."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
from decimal import Decimal
import json, os, zipfile
import numpy as np
import pandas as pd
from compute import OUT, ROOT

assert 'SLURM_JOB_ID' in os.environ
table=pd.read_csv(OUT/'tables/tick_by_market_year.csv')
inputs=pd.read_csv(OUT/'tables/input_files.csv')
found=[]
names=['agg_id','price','quantity','first_trade_id','last_trade_id','timestamp','maker']
for r in table[table.positive_below_tick_share>0].itertuples():
    info=inputs[(inputs.market==r.market)&(inputs.year==r.year)].iloc[0]
    lo=pd.Timestamp(r.sample_start_utc,tz='UTC').value//1000
    hi=pd.Timestamp(r.sample_end_utc_exclusive,tz='UTC').value//1000
    previous=None;before=len(found)
    with zipfile.ZipFile(info.source) as z:
        with z.open(info.zip_member) as f:
            header=not f.readline().decode().split(',')[0].isdigit()
        with z.open(info.zip_member) as f:
            for block in pd.read_csv(f,header=None,skiprows=int(header),usecols=range(7),names=names,dtype=str,chunksize=500000):
                if previous is not None:
                    block=pd.concat([previous,block],ignore_index=True)
                previous=block.iloc[[-1]].copy()
                raw=block.timestamp.to_numpy(np.int64)
                tt=raw*(1 if raw[0]>10**14 else 1000)
                cents=np.rint(block.price.to_numpy(float)*100).astype(np.int64)
                delta=abs(np.diff(cents))
                day=(tt-lo)//(86400*10**6)
                valid=(delta>0)&(delta<round(r.tick_USDT*100))&(day[:-1]==day[1:])&(tt[:-1]>=lo)&(tt[1:]<hi)
                for j in np.flatnonzero(valid):
                    left,right=block.iloc[j],block.iloc[j+1]
                    diff=abs(Decimal(right.price)-Decimal(left.price))
                    assert Decimal(0)<diff<Decimal(str(r.tick_USDT))
                    assert diff==Decimal(int(delta[j]))/Decimal(100)
                    found.append(dict(market=r.market,year=r.year,date=str(pd.Timestamp(int(tt[j])*1000,tz='UTC').date()),
                                      price_1_raw=left.price,price_2_raw=right.price,absolute_difference_USDT=str(diff),
                                      mode_tick_USDT=r.tick_USDT,agg_id_1=left.agg_id,agg_id_2=right.agg_id,
                                      timestamp_1_raw=left.timestamp,timestamp_2_raw=right.timestamp,
                                      raw_record_1=json.dumps(left.to_dict()),raw_record_2=json.dumps(right.to_dict()),
                                      source=info.source,zip_member=info.zip_member,decimal_verification_pass=True))
                if tt[-1]>=hi:
                    break
    assert len(found)-before==round(r.positive_below_tick_share*r.adjacent_trade_pairs)
pd.DataFrame(found).to_csv(OUT/'tables/submode_tick_raw_pairs.csv',index=False)
(OUT/'submode_verification.json').write_text(json.dumps(dict(job_id=os.environ['SLURM_JOB_ID'],pairs=len(found),all_decimal_checks_passed=True),indent=2))
print(json.dumps(dict(pairs=len(found),all_decimal_checks_passed=True)),flush=True)
