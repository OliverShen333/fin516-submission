"""Compare a newly computed general-model stage window with an explicit reference; never a producer.

Exact row identity/targets and tree arrays are hard gates. OLS uses the declared
analytic tolerance. NN estimates use grouped point metrics, not a prediction
tolerance; architecture, epochs and seeds must also be compared separately.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd


def compare(new, reference, neural=False, identical=False):
    rows = []
    schema = list(new) == list(reference)
    rows.append(dict(check='schema', passed=schema))
    if not schema:
        rows[-1].update(new_only=sorted(set(new)-set(reference)),
                        reference_only=sorted(set(reference)-set(new)))
        return rows
    if len(new) != len(reference):
        return rows + [dict(check='row_count', passed=False, new=len(new), reference=len(reference))]
    for col in new:
        a, b = new[col], reference[col]
        prediction = col.rsplit('_', 1)[-1]
        exact = identical or not prediction.startswith(('L', 'T', 'M')) or prediction.startswith('T')
        if not pd.api.types.is_numeric_dtype(a) or exact:
            passed = bool(a.equals(b))
            rows.append(dict(check=col, rule='exact', passed=passed))
        elif prediction.startswith('M') and neural:
            if prediction.endswith('0'):
                continue
            key = col.rsplit('_', 1)[0]
            y = new[key+'_y'].to_numpy(float)
            for sample in ['grid5', 'event']:
                base = new[sample].to_numpy(bool)
                z = abs(new.z.to_numpy(float))
                for lo, hi in [(0, np.inf), (0, 1), (1, 2), (2, 3), (3, 4), (4, 6), (6, np.inf)]:
                    mask = base & (z >= lo) & (z < hi)
                    if mask.sum() < 2:
                        continue
                    ya, xa, xb = y[mask], a.to_numpy(float)[mask], b.to_numpy(float)[mask]
                    den = np.square(ya-ya.mean()).sum()
                    for name, va, vb in [
                        ('ic', np.corrcoef(ya, xa)[0, 1], np.corrcoef(ya, xb)[0, 1]),
                        ('r2', 1-np.square(ya-xa).sum()/den, 1-np.square(ya-xb).sum()/den),
                    ]:
                        rows.append(dict(check=col, sample=sample, bin=[lo, str(hi)], metric=name,
                                         new=float(va), reference=float(vb),
                                         passed=bool(np.isclose(va, vb, atol=.001, rtol=.005, equal_nan=True))))
        else:
            delta = np.abs(a.to_numpy(float)-b.to_numpy(float))
            rows.append(dict(check=col, rule='analytic_atol_1e-9_rtol_1e-8',
                             max_abs=float(np.nanmax(delta, initial=0)),
                             different=int(np.count_nonzero(delta)),
                             passed=bool(np.allclose(a, b, atol=1e-9, rtol=1e-8, equal_nan=True))))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--new', type=Path, required=True)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--neural', action='store_true')
    parser.add_argument('--identical', action='store_true')
    args = parser.parse_args()
    rows = compare(pd.read_parquet(args.new), pd.read_parquet(args.reference), args.neural, args.identical)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    passed = all(r['passed'] for r in rows)
    args.output.write_text(json.dumps(dict(passed=passed, new=str(args.new),
                                         reference=str(args.reference), checks=rows), indent=2))
    print(json.dumps(dict(passed=passed, checks=len(rows), failures=[r for r in rows if not r['passed']])))
    raise SystemExit(0 if passed else 1)
