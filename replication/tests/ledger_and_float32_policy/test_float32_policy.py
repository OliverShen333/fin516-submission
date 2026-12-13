"""Policy boundaries, independent of the observed research result arrays."""
import gzip
import json
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np

PACKAGE=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(PACKAGE))
from compare_results import compare,float32_ulp_distance,float32_reference_ulp,category,FLOAT32_RULE


class Float32PolicyTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        self.a=self.root/'a';self.b=self.root/'b';self.a.mkdir();self.b.mkdir()
        self.manifest=self.root/'predictions.json'

    def tearDown(self):self.temp.cleanup()

    def declaration(self,name,**extra):
        self.manifest.write_text(json.dumps({'schema_version':1,'files':{name:dict(dtype='float32',locked_fit_sha256='a'*64,**extra)}}))

    def test_exact_ulp_distance_at_power_boundary_and_negative_values(self):
        for start in [np.float32(1),np.float32(2),np.float32(-1),np.float32(0)]:
            one=np.nextafter(start,np.float32(np.inf));two=np.nextafter(one,np.float32(np.inf))
            self.assertEqual(float32_ulp_distance(start,one),1)
            self.assertEqual(float32_ulp_distance(start,two),2)
        self.assertEqual(float32_ulp_distance(-0.0,0.0),0)

    def test_npy_one_ulp_pass_is_counted_two_ulps_fail(self):
        one=np.nextafter(np.float32(2),np.float32(np.inf));two=np.nextafter(one,np.float32(np.inf))
        np.save(self.a/'predictions.npy',np.array([2,2],dtype=np.float32))
        np.save(self.b/'predictions.npy',np.array([one,two],dtype=np.float32))
        self.declaration('predictions.npy')
        self.assertEqual(compare(self.a,self.b,self.root/'out',float32_predictions=self.manifest),1)
        report=json.loads((self.root/'out/comparison.json').read_text())
        self.assertEqual(report['summary']['ulp_only_prediction_passes'],1)
        self.assertEqual(report['first_failures'][0]['float32_ulp_distance'],2)
        self.assertEqual(compare(self.a,self.b,self.root/'repeat',repeat=True,float32_predictions=self.manifest),2)

    def test_csv_opt_in_does_not_relax_analytic_column(self):
        one=float(np.nextafter(np.float32(2),np.float32(np.inf)))
        (self.a/'predictions.csv').write_text('event_id,prediction,coefficient\n1,2,2\n')
        (self.b/'predictions.csv').write_text(f'event_id,prediction,coefficient\n1,{one},{one}\n')
        self.declaration('predictions.csv',columns=['prediction'])
        self.assertEqual(compare(self.a,self.b,self.root/'out',float32_predictions=self.manifest),1)
        self.assertEqual(category('coefficients.csv','coefficient',{'model':'N23'}),'analytic')

    def test_near_zero_floor_passes_6e_minus11_and_rejects_2e_minus9(self):
        refs=np.array([0,0,1,-3e-11],dtype=np.float32)
        new=np.array([6e-11,2e-9,np.nextafter(np.float32(1),np.float32(np.inf)),3e-11],dtype=np.float32)
        np.save(self.a/'predictions.npy',refs);np.save(self.b/'predictions.npy',new)
        self.declaration('predictions.npy')
        self.assertEqual(compare(self.a,self.b,self.root/'out',float32_predictions=self.manifest),1)
        report=json.loads((self.root/'out/comparison.json').read_text())
        self.assertEqual(report['summary']['absolute_floor_prediction_passes'],2)
        self.assertEqual(report['summary']['ulp_only_prediction_passes'],1)
        self.assertEqual(report['first_failures'][0]['key'],'[1]')
        self.assertEqual(compare(self.a,self.b,self.root/'repeat',repeat=True,float32_predictions=self.manifest),4)

    def test_reference_ulp_width_and_csv_float32_roundtrip(self):
        # At a binade boundary the reference's ULP spans two smaller steps below.
        ref=np.float32(2);lower=np.nextafter(np.nextafter(ref,np.float32(0)),np.float32(0))
        self.assertEqual(float(ref-lower),float(float32_reference_ulp(ref)))
        first=np.nextafter(np.nextafter(np.float32(1),np.float32(np.inf)),np.float32(np.inf))
        second=np.nextafter(first,np.float32(np.inf))
        (self.a/'predictions.csv').write_text(f'event_id,prediction\n1,{float(first)}\n2,{float(ref)}\n')
        (self.b/'predictions.csv').write_text(f'event_id,prediction\n1,{float(second)}\n2,{float(lower)}\n')
        self.declaration('predictions.csv',columns=['prediction'])
        self.assertEqual(compare(self.a,self.b,self.root/'out',float32_predictions=self.manifest),0)
        report=json.loads((self.root/'out/comparison.json').read_text())
        self.assertEqual(report['summary']['ulp_only_prediction_passes'],2)

    def test_printed_digit_change_fails_inside_neural_metric_tolerance(self):
        header='id,value,macro,unit\n'
        rid='p47.m.ALL.NN.fol.bp.h5.ic'
        (self.a/'ledger.csv').write_text(header+rid+',0.4004999999,0.400,correlation\n')
        (self.b/'ledger.csv').write_text(header+rid+',0.4005000001,0.401,correlation\n')
        self.assertEqual(compare(self.a,self.b,self.root/'out'),1)
        report=json.loads((self.root/'out/comparison.json').read_text())
        self.assertEqual(report['first_failures'][0]['column'],'macro')

    def test_invalid_dtype_nonfinite_and_metric_declaration_fail(self):
        np.save(self.a/'predictions.npy',np.array([1],dtype=np.float64))
        np.save(self.b/'predictions.npy',np.array([1],dtype=np.float64))
        self.declaration('predictions.npy')
        self.assertEqual(compare(self.a,self.b,self.root/'out',float32_predictions=self.manifest),1)
        with self.assertRaises(ValueError):float32_ulp_distance('nan',1)
        with self.assertRaises(ValueError):float32_ulp_distance('inf',1)
        np.save(self.a/'predictions.npy',np.array([np.nan],dtype=np.float32))
        np.save(self.b/'predictions.npy',np.array([np.nan],dtype=np.float32))
        self.assertEqual(compare(self.a,self.b,self.root/'nonfinite',float32_predictions=self.manifest),1)
        self.declaration('missing.npy')
        self.assertEqual(compare(self.a,self.b,self.root/'missing',float32_predictions=self.manifest),1)
        for column in ['ic','ic_lo','model_ic','model_r2']:
            self.declaration('metrics.csv',columns=[column])
            with self.assertRaises(ValueError):compare(self.a,self.b,self.root/('bad-'+column),float32_predictions=self.manifest)


if __name__=='__main__':unittest.main()
