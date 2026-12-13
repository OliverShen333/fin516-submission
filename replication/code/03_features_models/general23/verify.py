"""Fail the general23 reduction if production counts or numerical checks fail."""
import sys
from pathlib import Path
PACKAGE = next(p for p in Path(__file__).resolve().parents if (p/'config.py').is_file())
sys.path.insert(0, str(PACKAGE))
import config
import json
import os
import pandas as pd


def main():
    root = config.DATA_DIR/'derived/signal_dataset_v1/wf_v23_general23'
    table = config.RESULTS_DIR/'2026-12-05_general23/tables'
    months = os.environ.get('V18_MONTHS', ','.join(f'{y}-{m:02d}' for y in range(2021, 2026) for m in range(1, 13))).split(',')
    rows = []
    checks = {}
    for mo in months:
        now = json.loads((root/'timing'/f'{mo}.json').read_text())
        old = json.loads((root.parent/'wf_v18_unified/timing'/f'{mo}.json').read_text())
        if now['models'] != sorted(['L0', 'L1', 'L2', 'L3a', 'L3', 'T1', 'T2', 'T3']) or now['nosample']:
            raise AssertionError('Incomplete or diagnostic fit: '+mo)
        matched = now['n_grid'] == old['n_grid'] and now['n_event'] == old['n_event']
        rows.append(dict(month=mo, n_grid=now['n_grid'], n_event=now['n_event'], matched=matched))
        trials = pd.read_csv(root/'trials'/f'{mo}.csv')
        roles = trials.groupby('fit_role').size().to_dict()
        if roles != {'final': 20, 'inner': 120}:
            raise AssertionError('Incomplete production tree grid: '+mo)
        if mo == '2021-01':
            for name in ['lstsq', 'v18_parity']:
                result = json.loads((root/'checks'/f'{mo}_{name}.json').read_text())
                checks[name] = result
                if not result['passed']:
                    raise AssertionError('Independent check failed: '+name)
    symmetry = pd.read_csv(table/'symmetry.csv')
    leakage = pd.read_csv(table/'leakage.csv')
    mirror = bool(symmetry.passed.all() and symmetry.max_abs_sum.max() <= 1e-9)
    even = float(symmetry.loc[symmetry.model=='L3a', 'unforced_even_coef_max'].max())
    causal = bool(leakage.purge_s.min() >= 3600 and leakage.inner_purge_s.min() >= 3600
                  and not leakage.val_month_in_inner.any() and leakage.reads_max_month.max() <= '2025-12')
    passed = mirror and even < 1e-9 and causal and all(r['matched'] for r in rows)
    pd.DataFrame(rows).to_csv(table/'row_reconciliation.csv', index=False)
    result = dict(passed=passed, months=months, independent_checks=checks, mirror_pass=mirror,
                  unforced_even_coef_max=even, leakage_pass=causal, rows=rows)
    temporary = table/'acceptance.json.tmp'
    temporary.write_text(json.dumps(result, indent=2))
    temporary.replace(table/'acceptance.json')
    if not passed:
        raise AssertionError('See general23 tables/acceptance.json')


if __name__ == '__main__':
    main()
