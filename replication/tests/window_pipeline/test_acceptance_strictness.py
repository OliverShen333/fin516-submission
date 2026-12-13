"""Ensure acceptance cannot silently widen exact IDs or serialized predictions."""
import os
import unittest


@unittest.skipUnless(os.environ.get('SLURM_JOB_ID'), 'Numerical checks run under Slurm')
class AcceptanceStrictness(unittest.TestCase):
    def test_single_changed_event_id_fails(self):
        import pandas as pd
        from compare_window import compare_frame
        with self.assertRaises(AssertionError):
            compare_frame(pd.DataFrame({'event_id': [1, 2]}), pd.DataFrame({'event_id': [1, 3]}))

    def test_one_ulp_prediction_difference_fails_exact_comparison(self):
        import numpy as np
        import pandas as pd
        from compare_window import compare_frame
        a = np.array([1], dtype='float32')
        b = np.nextafter(a, np.float32(2))
        with self.assertRaises(AssertionError):
            compare_frame(pd.DataFrame({'prediction': a}), pd.DataFrame({'prediction': b}), exact_floats=True)

    def test_metric_outside_registered_tolerance_fails(self):
        import pandas as pd
        from compare_window import compare_frame
        with self.assertRaises(AssertionError):
            compare_frame(pd.DataFrame({'coef': [1.]}), pd.DataFrame({'coef': [1.000001]}))


if __name__ == '__main__':
    unittest.main()
