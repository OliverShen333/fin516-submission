"""S2.12 pred_fall.recover_E reconciliation failure.

recover_E added squared float32 residuals in float32 and compared the resulting cross-increment R2
with the lead-stability table, which accumulates the same float32 squares per day in float64
(rerun23_lead/lead_metrics.py, np.bincount). On 1e5-event samples the two differ by about 1e-5
percentage points, far above the 1e-9 reconciliation tolerance. The reconciliation must use the
reference definition; the tolerance stays strict.

The fixture has realistic magnitudes (about 1.9e5 events over 500 days, bps-scale targets, float32
columns as stored in the prediction parquet files).
"""
import ast
import re
import sys
import unittest
from pathlib import Path

import numpy as np

PACKAGE = Path(__file__).resolve().parents[2]
RECOVER = PACKAGE / 'code/05_sensitivity/pred_fall/recover_E.py'
LEAD = PACKAGE / 'code/05_sensitivity/rerun23_lead/lead_metrics.py'
sys.path.insert(0, str(PACKAGE))
import analytic  # noqa: E402


def load_sse_by_day():
    tree = ast.parse(RECOVER.read_text())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'sse_by_day')
    ns = {'np': np}
    exec(compile(ast.Module([fn], []), str(RECOVER), 'exec'), ns)
    return ns['sse_by_day']


def fixture(n=190_000, days=500, seed=516):
    rng = np.random.default_rng(seed)
    day = np.sort(rng.integers(0, days, n)).astype('U10')
    y = (rng.standard_t(4, n) * 30.0).astype('float32')
    l0 = np.full(n, 0.4, dtype='float32')
    own = (0.8 * y.astype('float64') * 0.2 + rng.normal(0, 25, n)).astype('float32')
    both = (own.astype('float64') + 0.15 * (y.astype('float64') - own) + rng.normal(0, 1, n)).astype('float32')
    return day, y, dict(L0=l0, B1s_own=own, B1s=both)


def reference_cross_increment(day, y, preds):
    """The definition used by rerun23_lead/lead_metrics.py line 21 (float32 squares, float64 per-day sums)."""
    _, di = np.unique(day, return_inverse=True)
    nd = di.max() + 1
    daily = {k: np.bincount(di, (y - p) ** 2, minlength=nd) for k, p in preds.items()}
    return 100 * (daily['B1s_own'].sum() - daily['B1s'].sum()) / daily['L0'].sum()


def increment(sse):
    return 100 * (sse['B1s_own'] - sse['B1s']) / sse['L0']


class SsePrecisionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.day, cls.y, cls.preds = fixture()
        cls.ref = reference_cross_increment(cls.day, cls.y, cls.preds)

    def test_float32_accumulation_reproduces_the_failure(self):
        old = {k: float(np.square(self.y - p).sum()) for k, p in self.preds.items()}
        self.assertGreater(abs(increment(old) - self.ref), 1e-9)
        self.assertFalse(analytic.matches(self.ref, increment(old), atol=1e-9, rtol=0))

    def test_reference_definition_reconciles_far_inside_the_strict_tolerance(self):
        sse_by_day = load_sse_by_day()
        new = {k: sse_by_day(self.y, p, self.day) for k, p in self.preds.items()}
        self.assertLessEqual(abs(increment(new) - self.ref), 1e-12)

    def test_promoting_to_float64_before_squaring_is_a_different_quantity(self):
        # The reference squares float32 residuals; a float64 recomputation does not reproduce it.
        wide = {k: float(np.square(self.y.astype(float) - p.astype(float)).sum()) for k, p in self.preds.items()}
        self.assertGreater(abs(increment(wide) - self.ref), 1e-9)

    def test_reference_producer_uses_the_same_expression(self):
        text = LEAD.read_text()
        self.assertIn('np.bincount(di,(y-p[f\'{t}_{l}\'].to_numpy())**2,minlength=nd)', text)

    def test_recover_E_source_has_no_float32_sum_of_squares_and_keeps_strict_check(self):
        text = RECOVER.read_text()
        self.assertIsNone(re.search(r'np\.square\([^)]*\)\.sum\(\)', text))
        self.assertIn("abs(err) <= 1e-09 and values['legacy']['n'] == r.n", text)
        self.assertIn('sse_by_day(y, q[', text)


if __name__ == '__main__':
    unittest.main()
