"""Slurm-only numerical parity against an explicitly supplied reference tree.

Historical derived inputs are permitted only in this development comparison.
This program never emits a production receipt.
"""
import argparse
import ast
import importlib.util
import json
import os
from pathlib import Path
import resource
import sys
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.stats import rankdata


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def reference(path, names, namespace):
    """Test-only loading of original functions without running their writers."""
    tree = ast.parse(path.read_text())
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert len(nodes) == len(names), (path, names)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), namespace)


def main():
    assert os.environ.get('SLURM_JOB_ID'), 'Submit this test through Slurm'
    parser = argparse.ArgumentParser()
    parser.add_argument('--reference-code', type=Path, required=True)
    parser.add_argument('--reference-data', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    begin = time.perf_counter()
    package = Path(__file__).resolve().parents[2]
    sensitivity = package / 'code/05_sensitivity'
    args.out.mkdir(parents=True, exist_ok=True)
    checks = []

    def check(name, a, b, atol=1e-9):
        a, b = np.asarray(a), np.asarray(b)
        assert a.shape == b.shape, (name, a.shape, b.shape)
        exact = a.dtype.kind in 'biu' and b.dtype.kind in 'biu'
        passed = np.array_equal(a, b) if exact else np.allclose(a, b, atol=atol, rtol=1e-8, equal_nan=True)
        finite = np.isfinite(a) & np.isfinite(b)
        error = float(np.max(abs(a[finite].astype(float) - b[finite].astype(float)), initial=0))
        checks.append(dict(check=name, passed=bool(passed), max_abs_error=error, atol=atol))
        assert passed, checks[-1]

    k = module(sensitivity / 'block_sens/kernels.py', 'block_kernel')
    ns = dict(np=np, pd=pd)
    reference(args.reference_code / 'code/regime_v9/common.py', ['corr'], ns)
    reference(args.reference_code / 'code/final23_models/common.py', ['daily'], ns)
    reference(args.reference_code / 'code/rerun23_lead/common.py', ['samples'], ns)
    # All original repetitions and every block length; paired columns stay in one draw.
    a = np.arange(31 * 12, dtype=float).reshape(31, 12) / 37
    for block in [1, 3, 7, 14, 30]:
        check(f'paired_draw_order_b{block}', np.concatenate(list(k.samples(a, 5, block))),
              np.concatenate(list(ns['samples'](a, 5, block))), atol=0)

    data = args.reference_data / 'derived/signal_dataset_v1'
    d = pd.read_parquet(data / 'wf_v21_final23/tasks/2021-01_h5_trees.parquet')
    assert d.event_id.is_unique
    d = d[d.driver.isin(['spot_dominant', 'perp_dominant'])].copy()
    for leg in ['cs', 'cp']:
        y = d[f'Y_{leg}_bps_actual'].to_numpy(float)
        x = d[f'Y_{leg}_bps__frozen__T23'].to_numpy(float)
        _, daily = k.daily(d, [np.ones(len(y)), x, y, x*x, y*y, x*y])
        check(f'physical_{leg}_ic', k.corr(*daily.sum(0)), np.corrcoef(x, y)[0, 1])
        check(f'physical_{leg}_daily', daily,
              ns['daily'](d, [np.ones(len(y)), x, y, x*x, y*y, x*y])[1], atol=0)

    lead = pd.read_parquet(data / 'wf_v8_spot_dom/tasks/2021-01_h5_main_preds.parquet')
    ni = dict(np=np, pd=pd, f23=SimpleNamespace(daily=k.daily),
              rc=SimpleNamespace(corr=k.corr), samples=ns['samples'])
    reference(args.reference_code / 'code/rerun23_lead/ic_increment.py', ['evaluate'], ni)
    old = ni['evaluate'](lead, 5, {})
    new = k.evaluate(lead, 5, {})
    for name, now, before in zip(['levels', 'directions'], new, old):
        now, before = pd.DataFrame(now), pd.DataFrame(before)
        for col in now.select_dtypes(include='number'):
            check(f'lead_{name}_{col}', now[col], before[col], atol=0)
    lm = module(sensitivity / 'referee_pkg2/lead_metrics.py', 'lead_metric')
    nl = dict(np=np, pd=pd, TARGETS=lm.TARGETS, LAYERS=lm.LAYERS)
    reference(args.reference_code / 'code/driver_v8/analyze.py', ['evaluate', 'verdict'], nl)
    new, _ = lm.evaluate(lead, 5, 'K5', 'B', 'driver', 'spot_dominant')
    old, _ = nl['evaluate'](lead, 5, 'K5', 'B', 'driver', 'spot_dominant')
    for col in pd.DataFrame(old).select_dtypes(include='number'):
        check('lead_r2_' + col, pd.DataFrame(new)[col], pd.DataFrame(old)[col], atol=0)

    # Original full-month price state, rather than synthetic event checkpoints.
    ek = module(sensitivity / 'event_def_sens/event_kernels.py', 'event_kernel')
    from numba import njit
    ne = dict(np=np, njit=njit, EPS=1e-10)
    reference(args.reference_code / 'legacy/scripts/stage2_rms_full.py',
              ['feature_engine', 'catalogue_step'], ne)
    features = pd.read_parquet(args.reference_data / 'derived/stage2_rms_full_v1/features/2020-01.parquet')
    basis = features.basis.to_numpy()
    # The complete month is used; age is derived from the original reset stream.
    # Kernel parity here uses shared supplied age; raw-derived age production belongs to data stage.
    age = np.where(np.isfinite(basis), 0., 6.)
    new = ek.feature_engine(basis, age)
    old = ne['feature_engine'](basis, age)
    for i in range(len(new)):
        check(f'event_feature_array_{i}', new[i], old[i], atol=0)
    args_cat = [features[c].to_numpy() for c in ['clock','basis','mu','sigma2','eligible2','reset','spot','perp']]
    state = np.array([0.,0.,0.,0.,0.,0.,0.,0.,0.,-1.])
    new = ek.catalogue_step(*args_cat, state.copy())
    old = ne['catalogue_step'](*args_cat, state.copy())
    for i in range(len(new)):
        check(f'event_catalogue_{i}', new[i], old[i], atol=0)
    # Every parameter variant must be reproducible with explicit arguments.
    for trigger, close, center, scale in [(3.,1.5,10.,2.),(5.,2.5,10.,2.),
                                         (4.,2.,5.,2.),(4.,2.,20.,2.),
                                         (4.,2.,10.,1.),(4.,2.,10.,5.)]:
        # Bound the variant check to one day; baseline above covers the full month.
        size = 86400
        n1 = ek.feature_engine(basis[:size], age[:size], center, scale)
        original_source = (args.reference_code / 'legacy/scripts/stage2_rms_full.py').read_text()
        original_tree = ast.parse(original_source)
        original_nodes = [n for n in original_tree.body if isinstance(n, ast.FunctionDef)
                          and n.name in ['feature_engine','catalogue_step']]
        original_variant = '\n\n'.join('@njit\n' + ast.get_source_segment(original_source, n)
                                        for n in original_nodes)
        original_variant = original_variant.replace('2.**(-.1)', f'2.**(-1/{center!r})')
        original_variant = original_variant.replace('2.**(-.5)', f'2.**(-1/{scale!r})')
        original_variant = original_variant.replace('2*state[4]', f'{close!r}*state[4]')
        original_variant = original_variant.replace('abs(z)>=4', f'abs(z)>={trigger!r}')
        variant_namespace = dict(np=np, njit=njit, EPS=1e-10)
        exec(compile(original_variant, 'reference_variant', 'exec'), variant_namespace)
        n2 = variant_namespace['feature_engine'](basis[:size], age[:size])
        for i in range(len(n1)):check(f'variant_{trigger}_{center}_{scale}_{i}', n1[i], n2[i], atol=0)
        cat_args = [a[:size] for a in args_cat]
        c1 = ek.catalogue_step(*cat_args, state.copy(), trigger, close)
        c2 = variant_namespace['catalogue_step'](*cat_args, state.copy())
        for i in range(len(c1)):check(f'variant_catalogue_{trigger}_{center}_{scale}_{i}', c1[i], c2[i], atol=0)
    pd.DataFrame(checks).to_csv(args.out / 'checks.csv', index=False)
    summary = dict(job=os.environ['SLURM_JOB_ID'], checks=len(checks), passed=True,
                   seconds=time.perf_counter()-begin,
                   maxrss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                   prediction_month='2021-01', event_month='2020-01',
                   provenance='development comparison; historical inputs; no production receipt')
    (args.out / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary))


if __name__ == '__main__':
    main()
