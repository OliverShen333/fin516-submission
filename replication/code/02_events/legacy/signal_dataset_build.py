"""Assemble the event-level signal table (one row per RMS2 event) from completed Stage II/III sources.
Dev months (2020-01..2024-12) go to dev/, 2025 months to lockbox_2025/ (never read by development code).
Usage: python signal_dataset_build.py [test]   (test = single month 2021-06 into test/)"""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
_fin_sys.path.insert(0, str(_fin_package / "code/01_data"))
from stage_io import frame as _atomic_frame, text as _atomic_text
import sys,json,numpy as np,pandas as pd
from pathlib import Path
R=Path(_fin_config.resolve('data', ''));D=R/'derived';OUT=D/'signal_dataset_v1'
H=[1,5,10,30,60]
FORM=['event_id','month','day','start','sign','basis0','mu0','sigma0','spot0','perp0','driver','formation_seconds','spot_push_bps','perp_push_bps','center_push_bps','anchor_residual_bps','initial_deviation_bps','formation_has_gap','overlaps_prior_event','same_second_reversal','same_second_reentry']
CONT=['event_id','form_spot_qty','form_spot_imbalance','form_perp_qty','form_perp_imbalance']
FUND=['event_id','pre_pair_active_pct','pre_vol_bps','pre_log_activity_ratio','pre_spot_quote_per_second','pre_perp_quote_per_second','pre_spot_imbalance','pre_perp_imbalance','funding_valid','funding_bps','funding_age_s','to_settlement_s','after_settlement_s']
LAB=['event_id']+[f'h{h}_{k}' for h in (1,5,60) for k in ('spot_norm','perp_norm','total_norm','spot_bps','perp_bps','total_bps','available')]
LAGS=['event_id']+[f's{k}' for k in range(1,6)]+[f'p{k}' for k in range(1,6)]+['ys','yp']
def main():
    test=len(sys.argv)>1 and sys.argv[1]=='test'
    f=pd.read_parquet(D/'stage3_formation_v1/formation_rms2.parquet',columns=FORM)
    c=pd.read_parquet(D/'stage3_continuous_v1/formation_rms2.parquet',columns=CONT)
    u=pd.read_parquet(D/'stage3_funding_v1/events_rms2.parquet',columns=list(dict.fromkeys(FUND+LAB)))
    n=len(f);assert f.event_id.is_unique
    if len(f.month.unique())==72:assert n==1908426
    e=f.merge(c,on='event_id',how='left',validate='one_to_one').merge(u,on='event_id',how='left',validate='one_to_one');assert len(e)==n
    e['d']=e.basis0-e.mu0;e['D']=e.d.abs();e['log_D']=np.log(e.D);e['log_sigma0']=np.log(e.sigma0);e['z']=e.D/e.sigma0
    e['direction']=np.where(e.d>0,'up','down')
    ws=e.spot_push_bps.clip(lower=0);wp=e.perp_push_bps.clip(lower=0);den=ws+wp
    e['q']=np.where(den>0,ws/den.where(den>0,1),np.nan)
    ts=pd.to_datetime(e.start,unit='s',utc=True)
    e['regime_fee']=np.select([ts<pd.Timestamp('2022-07-08T14:00Z'),ts<pd.Timestamp('2023-03-22T00:00Z')],['pre_zero_fee','zero_fee'],default='post_zero_fee')
    e['sample_split']=np.where(e.month.str[:4]=='2025','lockbox','dev')
    months=['2021-06'] if test else sorted(e.month.unique())
    tot=0
    for mo in months:
        m=e[e.month==mo].copy()
        for h in H:
            lg=pd.read_parquet(D/f'stage3_event_regression_v1/events/{mo}/rms2_h{h}.parquet',columns=LAGS).set_index('event_id')
            lg.columns=[f'{x}_h{h}' for x in lg.columns]
            m=m.join(lg,on='event_id',how='left')
            m[f'valid_h{h}']=m[f'ys_h{h}'].notna()
        sub='test' if test else ('lockbox_2025' if mo[:4]=='2025' else 'dev')
        (OUT/sub).mkdir(parents=True,exist_ok=True);_atomic_frame(m,'to_parquet',OUT/sub/f'{mo}.parquet', index=False);tot+=len(m)
        print('MONTH',mo,sub,len(m),flush=True)
    if not test:assert tot==n
    _atomic_text(OUT/('test_manifest.json' if test else 'manifest.json'),json.dumps(dict(rows=tot,months=len(months),horizons=H,columns=list(m.columns)),indent=1))
main()
