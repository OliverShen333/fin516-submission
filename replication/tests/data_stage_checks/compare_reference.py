"""Acceptance-only comparator; reference roots are explicit, never production defaults."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd


def compare(left, right, label, columns=None, filters=None):
    a = pd.read_parquet(left, columns=columns, filters=filters).reset_index(drop=True)
    b = pd.read_parquet(right, columns=columns, filters=filters).reset_index(drop=True)
    assert list(a.columns) == list(b.columns), (label, 'schema')
    assert len(a) == len(b), (label, len(a), len(b))
    max_error = 0.0
    exact = True
    for name in a:
        if name in ['half','end_code','overshoot_center','overshoot_opposite_band','close_month_row','duration_observed','horizon_s']:
            assert np.array_equal(a[name],b[name],equal_nan=True), (label,name,'integer field')
            continue
        if a[name].dtype.kind == 'f':
            av, bv = a[name].to_numpy(), b[name].to_numpy()
            equal = (av == bv) | (np.isnan(av) & np.isnan(bv))
            exact &= bool(equal.all())
            assert np.allclose(av, bv, equal_nan=True, atol=1e-9, rtol=1e-8), (label, name)
            finite = np.isfinite(av) & np.isfinite(bv)
            if finite.any():
                max_error = max(max_error, float(np.max(np.abs(av[finite]-bv[finite]))))
        else:
            pd.testing.assert_series_equal(a[name], b[name], check_names=False, check_dtype=False)
    return dict(label=label, rows=len(a), columns=len(a.columns), exact=exact, max_abs_error=max_error)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--reference-root', type=Path, required=True)
    parser.add_argument('--months', nargs='+', required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for month in args.months:
        for market in ['spot', 'perp']:
            rel = Path(f'derived/all_months_v1/prices/{month}/{market}.parquet')
            rows.append(compare(args.data_root/rel, args.reference_root/rel, f'{month}/{market}'))
        rel = Path(f'derived/stage2_rms_full_v1/features/{month}.parquet')
        rows.append(compare(args.data_root/rel, args.reference_root/rel, f'{month}/features'))
        for half in [2, 3]:
            for name in [f'events_rms{half}', f'survival_rms{half}', f'rms{half}_h1', f'rms{half}_h5']:
                rel = Path(f'derived/stage2_rms_full_v1/outcomes/{month}/{name}.parquet')
                rows.append(compare(args.data_root/rel, args.reference_root/rel, f'{month}/{name}'))
        for market in ['spot', 'perp']:
            rel = Path(f'derived/full_trade_audit_v1/{market}_{month}_daily.csv')
            a, b = pd.read_csv(args.data_root/rel), pd.read_csv(args.reference_root/rel)
            assert pd.to_datetime(a.date, utc=True).tolist() == pd.to_datetime(b.date, utc=True).tolist()
            assert np.array_equal(a.agg_records, b.agg_records)
        formation_columns = ['event_id','start','anchor_clock','formation_seconds','driver','spot_push_bps','perp_push_bps','center_push_bps','anchor_residual_bps','initial_deviation_bps','formation_has_gap','overlaps_prior_event','same_second_reentry','same_second_reversal','spot_positive_share']
        for half in [2,3]:
            rel = Path(f'derived/stage3_formation_v1/formation_rms{half}.parquet')
            rows.append(compare(args.data_root/rel, args.reference_root/rel, f'{month}/formation{half}', formation_columns, [('month','==',month)]))
            for rel in [Path(f'derived/stage3_continuous_v1/formation/{month}_rms{half}.parquet'),
                        Path(f'derived/stage3_period_v1/{month}_rms{half}.parquet'),
                        Path(f'derived/stage3_event_regression_v1/events/{month}/rms{half}_h5.parquet')]:
                rows.append(compare(args.data_root/rel, args.reference_root/rel, str(rel)))
        for rel in [Path(f'derived/signal_dataset_v1/dev/{month}.parquet'), Path(f'derived/signal_dataset_v1/lags_v3/{month}.parquet')]:
            rows.append(compare(args.data_root/rel, args.reference_root/rel, str(rel)))
    args.out.write_text(json.dumps(rows, indent=2)+'\n')
    print(json.dumps(rows, indent=2))


if __name__ == '__main__':
    main()
