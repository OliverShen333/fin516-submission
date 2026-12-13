"""Rebuild the preparation structure from the completed holdout caches."""
import json
from pathlib import Path
import sys

import pandas as pd

package = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(package), str(package/'code/01_data')]
import config
from stage_io import frame

ROOT = config.DATA_DIR/'derived/signal_dataset_v1'
OUT = ROOT/'wf_v30_oos2026'
RESULT = config.RESULTS_DIR/'2026-12-06_oos2026_run'
rows = []
for mo in pd.period_range('2025-01', '2026-11', freq='M').astype(str):
    raw=pd.read_parquet(ROOT/('lockbox_'+mo[:4])/(mo+'.parquet'))
    q=pd.read_parquet(OUT/'prepared/cache'/f'{mo}.parquet')
    rows.append(dict(month=mo,raw_rows=len(raw),prepared_rows=len(q),excluded=len(raw)-len(q),raw_unique=raw.event_id.is_unique,prepared_unique=q.event_id.is_unique,min_month=str(raw.month.min()),max_month=str(raw.month.max()),raw_start_min=float(raw.start.min()),raw_start_max=float(raw.start.max()),raw_columns=json.dumps(list(raw)),prepared_columns=json.dumps(list(q))))
frame(pd.DataFrame(rows), 'to_csv', RESULT/'tables/preparation_structure.csv', index=False)
