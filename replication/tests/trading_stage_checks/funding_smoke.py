"""Audit a month's funding-state features directly against raw funding ZIPs."""
import argparse
import json
from pathlib import Path
import zipfile
import numpy as np
import pandas as pd


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--events',type=Path,required=True)
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--archives',type=Path,nargs='+',required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    parts=[]
    for path in args.archives:
        with zipfile.ZipFile(path) as z:
            assert z.testzip() is None
            parts.append(pd.read_csv(z.open(z.namelist()[0])))
    settlements=pd.concat(parts).sort_values('calc_time')
    assert settlements.calc_time.is_unique
    e=pd.read_parquet(args.events)
    t=e.start.to_numpy()*1000
    ft=settlements.calc_time.to_numpy()
    ix=np.searchsorted(ft+60000,t,side='right')-1
    safe=ix.clip(0)
    valid=(ix>=0)&((t-ft[safe])<=28860000)
    rate=np.where(valid,settlements.last_funding_rate.to_numpy()[safe]*1e4,np.nan)
    np.testing.assert_array_equal(valid,e.funding_valid)
    np.testing.assert_allclose(rate,e.funding_bps,atol=1e-12,rtol=0,equal_nan=True)
    next_s=((np.floor(t/28800000)+1)*28800000-t)/1000
    np.testing.assert_allclose(next_s,e.to_settlement_s,atol=0,rtol=0)
    c=pd.read_parquet(args.cache)
    j=c.merge(e[['event_id','funding_bps','funding_valid','to_settlement_s']],on='event_id',validate='one_to_one')
    expected=np.where(j.funding_valid,j.funding_bps,np.nan)
    np.testing.assert_allclose(j.fund,expected,atol=1e-12,rtol=0,equal_nan=True)
    np.testing.assert_allclose(j.fund_x_sign,expected*j.sign,atol=1e-12,rtol=0,equal_nan=True)
    np.testing.assert_array_equal(j.near30,(j.to_settlement_s<=1800).astype(float))
    for h in [1,5]:
        for delay in [0,1,2]:
            np.testing.assert_allclose(c[f'g_L{delay}_h{h}'],c[f's_{delay}_{h}_cs']+c[f's_{delay}_{h}_cp'],atol=0,rtol=0,equal_nan=True)
    result=dict(raw_settlements=len(settlements),events=len(e),eligible_events=len(c),funded=int(valid.sum()),funding_guard_seconds=60,passed=True)
    args.out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))


if __name__=='__main__':main()
