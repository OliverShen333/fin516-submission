"""Numerical point/CI comparison of explicit general-model stage evaluation tables."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd


def compare(new, reference, neural=False):
    keys = [k for k in ['scope', 'month', 'period', 'horizon', 'leg', 'scale', 'model',
                       'subset', 'axis', 'bin', 'metric'] if k in new]
    a = new.set_index(keys).sort_index()
    b = reference.set_index(keys).sort_index()
    result = dict(row_keys_equal=a.index.equals(b.index), checks=[])
    if not result['row_keys_equal'] or not a.index.is_unique or not b.index.is_unique:
        result['passed'] = False
        return result
    result['point_rows'] = len(a)
    for col in ['n', 'bootstrap_reps', 'block_days', 'seed', 'hit_denominator', 'y_zero_n', 'x_zero_n']:
        if col in a and col in b:
            result['checks'].append(dict(column=col, passed=bool(np.array_equal(a[col], b[col]))))
    for col in ['value', 'ci_lo', 'ci_hi']:
        ci = col != 'value'
        delta = abs(a[col].to_numpy()-b[col].to_numpy())
        if ci:
            tol = np.where(a.reset_index().metric.isin(['quintile_spread', 'top_mean_bp']), .01, .001)
            okay = (delta <= tol) | (a[col].isna().to_numpy() & b[col].isna().to_numpy())
        else:
            okay = np.isclose(a[col], b[col], atol=.001 if neural else 1e-9,
                              rtol=.005 if neural else 1e-8, equal_nan=True)
        result['checks'].append(dict(column=col, passed=bool(okay.all()),
                                     max_abs=float(np.nanmax(delta, initial=0)),
                                     failed_rows=int((~okay).sum())))
    result['passed'] = all(c['passed'] for c in result['checks'])
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ['new', 'reference', 'output']:
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--neural', action='store_true')
    args = parser.parse_args()
    result = compare(pd.read_csv(args.new), pd.read_csv(args.reference), args.neural)
    args.output.write_text(json.dumps(result, indent=2))
    print(json.dumps(result))
    raise SystemExit(0 if result['passed'] else 1)
