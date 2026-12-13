"""Extend the shared MONTHS list in place with 2026-01..2026-11 (used only by ext2026 drivers).
Existing stage modules keep their 2020-2025 outputs; task ids 72..82 address the 2026 months."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
_fin_sys.path.insert(0, str(_fin_package / "code/01_data"))
import pandas as pd
import ema_missing_revision as _E
EXT=pd.date_range('2026-01-01','2026-11-01',freq='MS').strftime('%Y-%m').tolist()
for _m in EXT:
    if _m not in _E.MONTHS:_E.MONTHS.append(_m)
assert len(_E.MONTHS)==83 and _E.MONTHS[72]=='2026-01'
