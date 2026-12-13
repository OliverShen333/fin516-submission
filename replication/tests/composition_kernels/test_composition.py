"""Exercise legacy composition against the regime table's exact verdicts."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import pandas as pd


class CompositionTest(unittest.TestCase):
    def test_period_difference_verdict(self):
        path = Path(__file__).resolve().parents[2] / 'code/05_sensitivity/supp23/composition_kernels.py'
        spec = importlib.util.spec_from_file_location('kernel', path)
        kernel = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(kernel)
        kernel.REPS = 2
        kernel.TARGETS = ['y']
        kernel.PERIODS = {'a': ('0', '1'), 'b': ('1', '2')}
        kernel.PAIRS = [('b', 'a')]
        frame = pd.DataFrame(dict(day=['0', '1'], D=0., driver='balanced',
                                  act_common=0., y_actual=0., y_L0=1.,
                                  y_B1s=[1., 0.], y_FULL1s=[1., 0.]))
        kernel.readpred = lambda *_: frame
        saved = []
        kernel.write = lambda rows, *_: saved.extend(rows)
        with tempfile.TemporaryDirectory() as tmp:
            kernel.PARTS = kernel.OUT = Path(tmp)
            config = dict(mapping=[0], cuts=[1, 2], target=[1] + [0]*44)
            (kernel.OUT / 'composition_config.json').write_text(json.dumps(config))
            pd.DataFrame(dict(comparison='b-a', target='y', metric='r2',
                              layer=['B1s', 'FULL1s'], verdict=['change', 'no change'])
                         ).to_csv(kernel.PARTS / 'period_differences_h1.csv', index=False)
            kernel.part(1)
        self.assertEqual([r['verdict'] for r in saved if 'comparison' in r],
                         ['primarily relationship change', 'not applicable'])
