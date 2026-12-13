"""Post-hoc (LOGIC supplement S6): daily perp-dominant share and D median around three windows. Descriptive; no model fit; 2021-2025 only."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
_fin_sys.path.insert(0, str(_fin_package.parent))
from replication.code.driver_v8.atomic import atomic_csv, atomic_parquet
import numpy as np, pandas as pd
from pathlib import Path
ROOT=Path(_fin_config.resolve('data', 'derived/signal_dataset_v1'))
OUT=Path(_fin_config.resolve('repo', 'results/2026-12-03_regime_events/tables/daily_share_windows.csv'))
W=[('2022-02-10','2022-04-20'),('2022-06-01','2022-08-20'),('2023-02-10','2023-04-20')]
months=sorted({d[:7] for a,b in W for d in pd.date_range(a,b).strftime('%Y-%m-%d')})
rows=[]
for m in months:
    e=pd.read_parquet(ROOT/('lockbox_2025' if m.startswith('2025') else 'dev')/f'{m}.parquet',columns=['event_id','driver','D'])
    p=pd.read_parquet(ROOT/'wf_v9_K5S_roll/tasks'/f'{m}_h5_main_preds.parquet',columns=['event_id','day'])
    df=p.merge(e,on='event_id',validate='one_to_one')
    g=df.groupby('day')
    for day,s in g:
        if any(a<=day<=b for a,b in W):
            rows.append(dict(day=day,n=len(s),perp_share=float((s.driver=='perp_dominant').mean()),spot_share=float((s.driver=='spot_dominant').mean()),D_median=float(s.D.median())))
if OUT.exists(): raise FileExistsError(OUT)
atomic_csv(pd.DataFrame(rows).sort_values('day'), OUT,index=False); print(len(rows))
