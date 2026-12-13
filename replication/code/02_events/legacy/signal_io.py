"""Reader for the signal table (training+validation period).
Training+validation period: 2020-01..2025-12 (2025 released 2026-12-01). Strict OOS: 2026-01..2026-11, sealed (permissions 000); never listed here."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
_fin_sys.path.insert(0, str(_fin_package / "code/01_data"))
import os
import pandas as pd
from pathlib import Path
ROOT=Path(_fin_config.resolve('data', 'derived/signal_dataset_v1'))
DEV_MONTHS=[f'{y}-{m:02d}' for y in range(2020,2026) for m in range(1,13)]
DEV_MONTHS=os.environ.get('FIN516_MONTHS',','.join(DEV_MONTHS)).split(',')
OOS_MONTHS_SEALED=[f'2026-{m:02d}' for m in range(1,12)]
def _path(m):return ROOT/('dev' if m<'2025' else 'lockbox_2025')/f'{m}.parquet'
def load_dev(columns=None,months=None):
    months=DEV_MONTHS if months is None else list(months)
    assert all(m in DEV_MONTHS for m in months),'month outside development period (2026 is the sealed strict OOS)'
    return pd.concat([pd.read_parquet(_path(m),columns=columns) for m in months],ignore_index=True)
