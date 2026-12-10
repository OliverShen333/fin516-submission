"""Read-only grouping definitions copied from gross_cost_v19/compute.py."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import numpy as np
import pandas as pd
THETA = [-np.inf, 0, 0.25, 0.5, 1, 2, 3, 5]
COSTS = [28.0, 8.0, 11.4, 3.4]
PERIODS = {'P0': ('2021-01-01', '2022-07-08'), 'P1': ('2022-07-08', '2023-03-22'), 'P2a': ('2023-03-22', '2024-01-01'), 'P2b': ('2024-01-01', '2025-01-01'), 'P2c': ('2025-01-01', '2026-01-01')}

def groups(df):
    yield ('all', 'all', np.ones(len(df), bool))
    for y in range(2021, 2026):
        yield ('year', str(y), df.month.str.startswith(str(y)).to_numpy())
    day = df.day.astype(str).to_numpy()
    for (p, (a, b)) in PERIODS.items():
        yield ('period', p, (day >= a) & (day < b))
    ts = df.start.to_numpy()
    windows = [('early_conditional', '2021-01-01', '2021-12-21 06:00'), ('pre_zero_documented', '2021-12-21 06:00', '2022-07-08 14:00'), ('zero_fee', '2022-07-08 14:00', '2023-03-22'), ('post_zero_documented', '2023-03-22', '2023-06-01'), ('later_unknown', '2023-06-01', '2026-01-01')]
    for (lab, a, b) in windows:
        aa = int(pd.Timestamp(a, tz='UTC').timestamp())
        bb = int(pd.Timestamp(b, tz='UTC').timestamp())
        yield ('fee_segment', lab, (ts >= aa) & (ts < bb))
    D = df.D.to_numpy()
    for (lab, a, b) in [('<0.5', 0, 0.5), ('0.5-1', 0.5, 1), ('1-2', 1, 2), ('>=2', 2, np.inf)]:
        yield ('D', lab, (D >= a) & (D < b))
    for dr in ['spot_dominant', 'perp_dominant', 'balanced']:
        yield ('driver', dr, (df.driver == dr).to_numpy())
