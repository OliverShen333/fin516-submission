"""Slurm-only edge cases for the float32 prediction ULP rule."""
import os
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'code/05_sensitivity/referee_pkg2'))
from prediction_parity import compare_prediction


class PredictionPolicy(unittest.TestCase):
    def test_signed_values_and_one_ulp(self):
        ref=np.array([-2.,-1.,0.,1.,2.],dtype=np.float32)
        one=np.nextafter(ref,np.full_like(ref,np.inf))
        report=compare_prediction(one,ref)
        self.assertTrue(report['passed'])
        self.assertTrue(report['ulp_only_pass'])
        self.assertEqual(report['max_float32_ulp'],1)
        two=np.nextafter(one,np.full_like(one,np.inf))
        self.assertFalse(compare_prediction(two,ref)['passed'])

    def test_no_blanket_absolute_floor_near_zero(self):
        near=compare_prediction(np.array([6e-11],dtype='float32'),np.array([0.],dtype='float32'))
        self.assertTrue(near['passed'])
        self.assertEqual(near['floor_only_values'],1)
        self.assertTrue(near['absolute_floor_pass'])
        self.assertFalse(compare_prediction(np.array([2e-9],dtype='float32'),np.array([0.],dtype='float32'))['passed'])
        self.assertFalse(compare_prediction(np.array([1e-8],dtype='float32'),np.array([0.],dtype='float32'))['passed'])
        self.assertTrue(compare_prediction(np.array([-0.],dtype='float32'),np.array([0.],dtype='float32'))['exact'])

    def test_reference_magnitude_spacing_at_power_of_two(self):
        ref=np.array([1.],dtype=np.float32)
        below=np.nextafter(np.nextafter(ref,np.zeros_like(ref)),np.zeros_like(ref))
        self.assertEqual(compare_prediction(below,ref)['max_float32_ulp'],2)
        self.assertTrue(compare_prediction(below,ref)['passed'])

    def test_float64_and_nonfinite(self):
        self.assertFalse(compare_prediction(np.array([1.+1e-7]),np.array([1.]))['passed'])
        self.assertFalse(compare_prediction(np.array([np.nan],dtype='float32'),np.array([np.nan],dtype='float32'))['passed'])
        self.assertFalse(compare_prediction(np.array([np.inf],dtype='float32'),np.array([np.inf],dtype='float32'))['passed'])


if __name__=='__main__':
    assert os.environ.get('SLURM_JOB_ID'),'Run numerical tests in Slurm'
    unittest.main()
