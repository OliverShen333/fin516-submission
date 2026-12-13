"""Verify H8 full refits preserve every overlapping historical-base prediction."""
import argparse
import json
from pathlib import Path

import pandas as pd
from compare_window import compare_frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True, help='New signal_dataset_v1 root')
    parser.add_argument('--month', default='2021-01')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for driver in ['perp', 'spot']:
        for h in [1, 5, 10, 30, 60]:
            filename = f'{args.month}_h{h}_main_preds.parquet'
            base = pd.read_parquet(args.data/f'wf_v8_{driver}_dom/tasks'/filename)
            full = pd.read_parquet(args.data/f'wf_v8_{driver}_dom_full/tasks'/filename)
            assert full.event_id.is_unique
            assert all(f'Y_{leg}_{scale}_FULL1s' in full for leg in ['cs', 'cp'] for scale in ['norm', 'bps'])
            compare_frame(base, full[list(base.columns)], exact_floats=True)
            rows.append(dict(driver=driver, horizon=h, rows=len(base), shared_columns=len(base.columns), passed=True))
    args.output.write_text(json.dumps(rows, indent=2))
    print('H8 full/base overlap passed:', len(rows), 'comparisons')


if __name__ == '__main__':
    main()
