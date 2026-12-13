"""Rebuild the all-event K5/K1 checks and driver exports before gate A."""
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

PACKAGE = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(PACKAGE), str(PACKAGE.parent)]
import config
import replication.code.driver_v8.analyze as driver
from replication.code.driver_v8.atomic import atomic_csv


def prepare():
    (driver.OUT / "qc").mkdir(parents=True, exist_ok=True)
    driver.prepare()
    # Only these point estimates from missing_v4/supplement_common are read.
    rows = []
    for variant in ('K5', 'K1'):
        for h in driver.H:
            daily = []
            for month in driver.MONTHS:
                path = driver.ROOT / f'wf_v4_{variant}/tasks/{month}_h{h}_main_preds.parquet'
                cols = [f'{t}_{l}' for t in driver.TARGETS for l in ['actual', *driver.LAYERS]]
                frame = pd.read_parquet(path, columns=['day', *cols])
                _, ix = np.unique(frame.day.to_numpy(), return_inverse=True)
                daily.append({(t, l): np.bincount(ix, (frame[f'{t}_actual'].to_numpy() -
                                                        frame[f'{t}_{l}'].to_numpy()) ** 2)
                              for t in driver.TARGETS for l in driver.LAYERS})
            def increment(target):
                def series(layer):
                    return np.concatenate([d[target, layer] for d in daily])
                return 100 * (series('B1s_own') - series('B1s')).sum() / series('L0').sum()
            for scale in ('norm', 'bps'):
                s = increment('Y_cs_' + scale)
                p = increment('Y_cp_' + scale)
                rows.append(dict(sample='all', variant=variant, horizon=h, target_scale=scale,
                                 inc_spot_target=s, inc_perp_target=p, diff_abs=s-p))
    atomic_csv(pd.DataFrame(rows), driver.BASE / 'results/2026-12-01_missing_data_rule/tables/asymmetry_absolute.csv', index=False)


def merge():
    driver.merge()
    tables = driver.OUT / 'tables'
    a = pd.read_csv(tables / 'asymmetry_by_driver.csv')
    b = pd.read_csv(tables / 'asymmetry_refit_by_driver.csv')
    rows = []
    for df in (a[a.variant == 'K5'], b):
        for _, r in df[df.horizon.isin([1, 5]) & df.subset.isin(driver.DRIVERS[:2])].iterrows():
            row = dict(version=r.version, h=r.horizon, scale=r.target_scale, group=r.subset, n=int(r.n))
            for key in ('inc_spot', 'inc_perp', 'diff'):
                row[key] = f'{r[key]:.6f}'
                row[key + ' 95% CI'] = f'[{r[key+"_ci_lo"]:.6f}, {r[key+"_ci_hi"]:.6f}]'
            rows.append(dict(row, verdict=r.verdict))
    atomic_csv(pd.DataFrame(rows), tables / 'headline.csv', index=False)


if __name__ == '__main__':
    assert os.environ.get('SLURM_JOB_ID')
    {'prepare': prepare, 'merge': merge}[sys.argv[1]]()
