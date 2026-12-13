"""Monthly D median and follower-leg mean target (bp), h=5, 2021-01..2025-12. Descriptive aggregation only; no model fit."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
_fin_sys.path.insert(0, str(_fin_package.parent))
from replication.code.driver_v8.atomic import atomic_csv, atomic_parquet
import sys, numpy as np, pandas as pd
from pathlib import Path
ROOT=Path(_fin_config.resolve('data', 'derived/signal_dataset_v1'))
OUT=Path(_fin_config.resolve('repo', 'results/2026-12-03_regime_events/tables/monthly_extra.csv'))
rows=[]
for y in range(2021,2026):
    for mo in range(1,13):
        m=f'{y}-{mo:02d}'
        src=ROOT/('lockbox_2025' if y==2025 else 'dev')/f'{m}.parquet'
        e=pd.read_parquet(src,columns=['event_id','driver','D'])
        p=pd.read_parquet(ROOT/'wf_v9_K5S_roll/tasks'/f'{m}_h5_main_preds.parquet',columns=['event_id','day','Y_cs_bps_actual','Y_cp_bps_actual'])
        df=p.merge(e,on='event_id',how='left',validate='one_to_one')
        assert df.driver.notna().all()
        for d in ['all','combined','spot_dominant','perp_dominant']:
            s=df if d=='all' else (df[df.driver.ne('balanced')] if d=='combined' else df[df.driver.eq(d)])
            spot=s.driver.eq('spot_dominant').to_numpy()
            fol=np.where(spot,s.Y_cp_bps_actual.to_numpy(),s.Y_cs_bps_actual.to_numpy())
            lead=np.where(spot,s.Y_cs_bps_actual.to_numpy(),s.Y_cp_bps_actual.to_numpy())
            rows.append(dict(month=m,driver=d,n=len(s),D_median=float(s.D.median()),D_mean=float(s.D.mean()),follower_bp_mean=float(fol.mean()) if d!='all' else np.nan,leader_bp_mean=float(lead.mean()) if d!='all' else np.nan))
OUT.parent.mkdir(parents=True,exist_ok=True)
if OUT.exists(): raise FileExistsError(OUT)
atomic_csv(pd.DataFrame(rows), OUT,index=False)
print('done',len(rows))
