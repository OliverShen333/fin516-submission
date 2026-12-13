"""no exact floating-point equality against a reference in shipped code.

The scan in exact_equality_scan.py lists every comparison that may apply == / array_equal to computed floats.
Each one must be recorded in exact_equality_audit.json with the reason it is legitimately exact
(identifiers, counts, integers, strings, copies of stored values); everything else uses the analytic
comparison of analytic.py (atol 1e-9, rtol 1e-8). A new float exact check therefore fails here.
"""
import json
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PACKAGE = HERE.parents[1]
sys.path[:0] = [str(HERE), str(PACKAGE)]
import exact_equality_scan as scan  # noqa: E402
import analytic  # noqa: E402

AUDIT = json.loads((HERE / 'exact_equality_audit.json').read_text())


class StaticGate(unittest.TestCase):
    def test_every_exact_comparison_is_reviewed(self):
        recorded = {(row['file'], row['statement']) for row in AUDIT['legitimate_exact']}
        new = [f'{f}:{line} [{kind}] {statement[:140]}' for f, line, kind, statement in scan.scan() if (f, statement) not in recorded]
        self.assertEqual(new, [], 'New exact equality on a possibly floating-point value: use analytic.close/matches '
                                  '(atol 1e-9, rtol 1e-8) or record why it is exact in tests/catalogue_and_exact_equality/exact_equality_audit.json')

    def test_audit_entries_carry_a_reason(self):
        for row in AUDIT['legitimate_exact']:
            self.assertTrue(row['reason'].strip(), row)
            self.assertEqual(row['decision'], 'legitimate-exact')

    def test_the_failure_13_patterns_are_detected(self):
        for source in ['assert err==0,(tm,err)', 'ok=err==0', 'checks.append(dict(passed=err==0))', 'assert np.array_equal(pred,saved)',
                       "assert (r['max_prediction_error'] == 0 for r in rows)", 'assert abs(a-b)==0', 'assert float(x)==0.0',
                       'pd.testing.assert_frame_equal(a,b,check_exact=True)', 'assert df.equals(other)']:
            self.assertTrue(scan.scan_source(source), source)

    def test_integer_and_label_checks_are_not_findings(self):
        for source in ["assert len(a)==3", "assert tm=='2021-01'", 'assert counts.sum()==n and a.shape==b.shape']:
            kinds = [k for _, _, k, _ in scan.scan_source(source)]
            self.assertFalse([k for k in kinds if k.startswith('compare:reference') or k.startswith('compare:float')], source)

    def test_slopes_direct_uses_the_analytic_comparison(self):
        for name in ['run.py', 'finalize.py']:
            text = (PACKAGE / 'code/05_sensitivity/slopes_direct' / name).read_text()
            self.assertIn('_parity', text)
        self.assertNotIn('err==0', (PACKAGE / 'code/05_sensitivity/slopes_direct/run.py').read_text())
        self.assertNotIn("== 0 for r in fitchecks", (PACKAGE / 'code/05_sensitivity/slopes_direct/finalize.py').read_text())

    def test_rounding_noise_passes_and_real_differences_fail(self):
        rng = np.random.default_rng(1)
        saved = rng.normal(size=1000)
        noisy = saved + 3e-14                      # the observed acceptance run difference
        self.assertTrue(analytic.matches(saved, noisy))
        self.assertTrue(np.all(analytic.close(saved, noisy)))
        moved = saved.copy()
        moved[5] += 1e-6                           # a real difference stays visible
        self.assertFalse(analytic.matches(saved, moved))
        with self.assertRaises(ValueError):
            analytic.close(saved, saved[:-1])

    def test_audit_has_the_converted_list(self):
        self.assertGreaterEqual(len(AUDIT['converted']), 20)
        for row in AUDIT['converted']:
            self.assertTrue((PACKAGE / row['file']).is_file(), row['file'])


if __name__ == '__main__':
    unittest.main()
