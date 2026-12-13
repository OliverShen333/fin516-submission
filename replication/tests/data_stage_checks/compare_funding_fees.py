"""Compare independently rebuilt funding/fee outputs with explicit baselines."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--results', required=True, type=Path)
parser.add_argument('--reference-funding', required=True, type=Path)
parser.add_argument('--reference-fees', required=True, type=Path)
parser.add_argument('--fee-results', type=Path)
parser.add_argument('--out', required=True, type=Path)
args = parser.parse_args()
new = pd.read_csv(args.results/'2026-12-06_data_summary/funding_stats.csv')
ref = pd.read_csv(args.reference_funding)
assert list(new.columns) == list(ref.columns)
errors = {}
for column in new:
    if column in ['mean', 'median', 'q10', 'q90']:
        delta = float(np.max(np.abs(new[column]-ref[column])))
        assert delta <= 1e-12, (column, delta)
        errors[column] = delta
    else:
        assert new[column].tolist() == ref[column].tolist(), column
fees = []
for name in ['fee_schedule.csv', 'market_maker_programs.csv', 'zero_fee_windows.csv', 'scenario_values.csv']:
    a = pd.read_csv((args.fee_results or args.results)/'2026-12-04_binance_fees/tables'/name, dtype=str).fillna('')
    b = pd.read_csv(args.reference_fees/'tables'/name, dtype=str).fillna('')
    if name == 'zero_fee_windows.csv':
        # A source-link sentence was clarified; rates, dates and rows retain
        # exact comparison. Normalize only that documented TUSD sentence.
        mask = b.pair_scope.eq('BTC/TUSD')
        b.loc[mask,'conditions'] = b.loc[mask,'conditions'].str.replace(
            r'(?<=Z22; )[^;]+?detail currently redirects',
            'Linked announcement detail currently redirects',regex=True)
    pd.testing.assert_frame_equal(a, b, check_exact=True)
    fees.append(dict(table=name, rows=len(a), exact=True,
                     documentary_normalization='TUSD source-link sentence' if name=='zero_fee_windows.csv' else None))
report = dict(funding_rows=len(new), funding_max_abs_bp=errors, fees=fees)
args.out.write_text(json.dumps(report, indent=2)+'\n')
print(json.dumps(report, indent=2))
