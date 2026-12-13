"""Frozen predictions only; run numerical work inside Slurm."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
"""Assemble sensitivity tables and a factual appendix paragraph after all gates."""
import os, json
import pandas as pd
import numpy as np
from event_def_pipeline import OUT, RES, VARIANTS, variant_root

def main():
    assert os.environ.get('SLURM_JOB_ID')
    d = pd.concat([pd.read_csv(RES / 'tables' / f'summary_{v}.csv', float_precision='round_trip') for v in VARIANTS], ignore_index=True)
    assert not d.duplicated(['variant', 'sample/period', 'statistic']).any()
    assert np.isfinite(d.value).all() and d.n.gt(0).all()
    boot = d.reps.notna()
    assert d.loc[boot, 'reps'].eq(9999).all() and d.loc[boot, 'seed'].eq(20261553).all()
    assert np.isfinite(d.loc[boot, ['lo', 'hi']]).all().all() and d.loc[boot, 'lo'].le(d.loc[boot, 'hi']).all()
    reference = set(map(tuple, d.loc[d.variant.eq('base'), ['sample/period', 'statistic']].to_numpy()))
    assert all((set(map(tuple, d.loc[d.variant.eq(v), ['sample/period', 'statistic']].to_numpy())) == reference for v in VARIANTS))
    path = RES / 'tables/event_def_sens_summary.csv'
    assert not path.exists()
    d.to_csv(path, index=False, float_format='%.17g')
if __name__ == '__main__':
    main()
