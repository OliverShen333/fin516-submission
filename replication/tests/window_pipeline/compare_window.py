"""Compare newly computed historical predictions, metrics and coefficients.

This acceptance command alone may read an explicitly supplied historical root.
It never supplies inputs to a producer. Run under Slurm.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype, is_bool_dtype


def compare_frame(new, old, exact_floats=False):
    if list(new.columns) != list(old.columns):
        raise AssertionError(f'Column mismatch: {list(new.columns)} vs {list(old.columns)}')
    if len(new) != len(old):
        raise AssertionError(f'Row count: {len(new)} vs {len(old)}')
    errors = {}
    for col in new:
        a, b = new[col], old[col]
        if is_numeric_dtype(a) and not is_bool_dtype(a):
            if a.dtype.kind in 'iu' or col in ['n_train', 'n_test', 'horizon']:
                np.testing.assert_array_equal(a, b, err_msg=col)
            elif exact_floats:
                np.testing.assert_array_equal(a, b, err_msg=col)
            else:
                np.testing.assert_allclose(a, b, atol=1e-9, rtol=1e-8, equal_nan=True, err_msg=col)
            delta = np.abs(a.to_numpy(float)-b.to_numpy(float))
            errors[col] = float(np.max(delta[np.isfinite(delta)], initial=0))
        else:
            pd.testing.assert_series_equal(a, b, check_dtype=False, check_names=False)
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--new', type=Path, required=True, help='New signal_dataset_v1 root')
    parser.add_argument('--reference', type=Path, required=True, help='Historical signal_dataset_v1 root; comparison only')
    parser.add_argument('--month', default='2021-01')
    parser.add_argument('--target-end-month', help='Explicit bounded-smoke target endpoint; compare only reference events inside it')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    results = []
    event_clock = None
    if args.target_end_month:
        events = pd.read_parquet(args.reference / ('lockbox_2025' if args.month.startswith('2025') else 'dev') / f'{args.month}.parquet', columns=['event_id', 'start'])
        assert events.event_id.is_unique
        event_clock = events.set_index('event_id').start
        end_second = int(pd.Period(args.target_end_month, freq='M').end_time.value//1_000_000_000)
    for directory in ['wf_v4_K5', 'wf_v4_K1', 'wf_v8_perp_dom', 'wf_v8_spot_dom', 'wf_v9_K5S_roll']:
        for h in ([1, 5, 60] if directory.startswith('wf_v9') else [1, 5, 10, 30, 60]):
            omitted_reference_events = 0
            serialized_validation = {}
            for suffix in ['main_preds.parquet', 'metrics.csv', 'coef.csv']:
                name = Path(directory) / 'tasks' / f'{args.month}_h{h}_{suffix}'
                try:
                    if suffix.endswith('parquet'):
                        new, old = pd.read_parquet(args.new/name), pd.read_parquet(args.reference/name)
                        if event_clock is not None:
                            clock = old.event_id.map(event_clock)
                            assert clock.notna().all()
                            inside = clock + h <= end_second
                            omitted_reference_events = int((~inside).sum())
                            old = old.loc[inside].reset_index(drop=True)
                        for target in ['Y_cs_norm', 'Y_cp_norm', 'Y_cs_bps', 'Y_cp_bps', 'Y_diff_norm']:
                            if target+'_actual' not in new:
                                continue
                            actual = new[target+'_actual'].to_numpy(float)
                            baseline = new[target+'_L0'].to_numpy(float)
                            sst = float(np.square(actual-baseline).sum())
                            for column in new:
                                if column.startswith(target+'_') and column != target+'_actual':
                                    prediction = new[column].to_numpy(float)
                                    sse = float(np.square(actual-prediction).sum())
                                    serialized_validation[(target, column[len(target)+1:])] = dict(n_test=len(new), sse=sse, sst=sst, oos_r2=1-sse/sst if sst else None)
                    else:
                        try:
                            new, old = pd.read_csv(args.new/name), pd.read_csv(args.reference/name)
                        except pd.errors.EmptyDataError:
                            assert (args.new/name).read_bytes().strip() == (args.reference/name).read_bytes().strip()
                            results.append(dict(file=str(name), passed=True, empty=True))
                            continue
                    boundary_audit = {}
                    if suffix == 'metrics.csv' and omitted_reference_events:
                        excluded = ['sse', 'sst', 'oos_r2', 'ic', 'ic_rank']
                        expected_n = next(iter(serialized_validation.values()))['n_test']
                        assert new.n_test.eq(expected_n).all()
                        np.testing.assert_allclose(new.oos_r2, 1-new.sse/new.sst, atol=1e-9, rtol=1e-8)
                        old = old.copy()
                        old['n_test'] = expected_n
                        boundary_audit = dict(omitted_reference_events=omitted_reference_events,
                            excluded_unchanged_sample_comparison_columns=excluded,
                            reason='The reference CSV validation metrics include targets after the explicit smoke endpoint; training fields and coefficients remain comparable',
                            serialized_validation={str(key): value for key, value in serialized_validation.items()})
                        new = new.drop(columns=[c for c in excluded if c in new])
                        old = old.drop(columns=[c for c in excluded if c in old])
                    errors = compare_frame(new, old, exact_floats=suffix.endswith('parquet'))
                    results.append(dict(file=str(name), passed=True, rows=len(new), omitted_reference_events=omitted_reference_events, max_abs_delta=errors, boundary_audit=boundary_audit))
                except Exception as error:
                    results.append(dict(file=str(name), passed=False, error=str(error)))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = dict(month=args.month, target_end_month=args.target_end_month, passed=all(r['passed'] for r in results), comparisons=results)
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps(dict(passed=report['passed'], comparisons=len(results), failures=[r for r in results if not r['passed']]), indent=2))
    if not report['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
