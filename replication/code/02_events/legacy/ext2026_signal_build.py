"""Assemble the 2026 event table (strict OOS) with exactly the dev schema. Output: derived/signal_dataset_v1/lockbox_2026/<month>.parquet"""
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
R=Path(_fin_config.resolve('data', ''));D=R/'derived';ROOT=D/'signal_dataset_v1';EXT=ROOT/'ext2026';OUT=ROOT/'lockbox_2026';OUT.mkdir(parents=True,exist_ok=True)
H=[1,5,10,30,60]
FORM=['event_id','month','day','start','sign','basis0','mu0','sigma0','spot0','perp0','driver','formation_seconds','spot_push_bps','perp_push_bps','center_push_bps','anchor_residual_bps','initial_deviation_bps','formation_has_gap','overlaps_prior_event','same_second_reversal','same_second_reentry']
CONT=['event_id','form_spot_qty','form_spot_imbalance','form_perp_qty','form_perp_imbalance']
PER=['event_id','pre_pair_active_pct','pre_vol_bps','pre_log_activity_ratio','pre_spot_quote_per_second','pre_perp_quote_per_second','pre_spot_imbalance','pre_perp_imbalance']+[f'h{h}_{k}' for h in (1,5,60) for k in ('spot_norm','perp_norm','total_norm','spot_bps','perp_bps','total_bps','available')]
FUNDC=['event_id','funding_valid','funding_bps','funding_age_s','to_settlement_s','after_settlement_s']
LAGS=['event_id']+[f's{k}' for k in range(1,6)]+[f'p{k}' for k in range(1,6)]+['ys','yp']
fm=pd.read_parquet(EXT/'funding_match_rms2_2026.parquet',columns=FUNDC)
f=pd.read_parquet(D/'stage3_formation_v1/ext2026/formation_rms2.parquet',columns=FORM)
dev_cols=list(pd.read_parquet(ROOT/'dev/2021-06.parquet').columns);tot=0;rows={}
for mo in [f'2026-{k:02d}' for k in range(1,12)]:
    e=f[f.month==mo].copy()
    c=pd.read_parquet(D/'stage3_continuous_v1/formation'/f'{mo}_rms2.parquet',columns=CONT);e=e.merge(c,on='event_id',how='left',validate='one_to_one')
    u=pd.read_parquet(D/'stage3_period_v1'/f'{mo}_rms2.parquet',columns=PER);e=e.merge(u,on='event_id',how='left',validate='one_to_one')
    e=e.merge(fm,on='event_id',how='left',validate='one_to_one')
    e['d']=e.basis0-e.mu0;e['D']=e.d.abs();e['log_D']=np.log(e.D);e['log_sigma0']=np.log(e.sigma0);e['z']=e.D/e.sigma0;e['direction']=np.where(e.d>0,'up','down')
    ws=e.spot_push_bps.clip(lower=0);wp=e.perp_push_bps.clip(lower=0);den=ws+wp;e['q']=np.where(den>0,ws/den.where(den>0,1),np.nan)
    ts=pd.to_datetime(e.start,unit='s',utc=True);e['regime_fee']=np.select([ts<pd.Timestamp('2022-07-08T14:00Z'),ts<pd.Timestamp('2023-03-22T00:00Z')],['pre_zero_fee','zero_fee'],default='post_zero_fee');e['sample_split']='oos2026'
    for h in H:
        lg=pd.read_parquet(D/f'stage3_event_regression_v1/events/{mo}/rms2_h{h}.parquet',columns=LAGS).set_index('event_id');lg.columns=[f'{x}_h{h}' for x in lg.columns]
        e=e.join(lg,on='event_id',how='left');e[f'valid_h{h}']=e[f'ys_h{h}'].notna()
    assert set(dev_cols)==set(e.columns),(set(dev_cols)^set(e.columns));e=e[dev_cols]
    _atomic_frame(e,'to_parquet',OUT/f'{mo}.parquet', index=False);tot+=len(e);rows[mo]=len(e);print('MONTH',mo,len(e),flush=True)
_atomic_text(ROOT/'manifest_2026.json',json.dumps(dict(rows=tot,months=rows,columns=dev_cols),indent=1));print('TOTAL',tot)
