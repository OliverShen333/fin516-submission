"""Synthetic numerical invariants, run inside the stage's Slurm environment."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest
import tempfile
import numpy as np

PACKAGE = Path(__file__).resolve().parents[2]
HERE = PACKAGE/'code/03_features_models/general_v18'


def _prepare_layout():
    """Create the code compatibility layout the research modules import from (idempotent)."""
    os.environ.setdefault('FIN516_WORK_DIR', tempfile.mkdtemp(prefix='fin516-tests-'))
    sys.path.insert(0, str(PACKAGE))
    import config
    config.prepare_layout()


_prepare_layout()
sys.path.insert(0, str(HERE))
import adapter
import fit18 as h18


class Contract(unittest.TestCase):
    def test_original_features_and_tree_grid(self):
        self.assertEqual(len(h18.GCOLS), 33)
        self.assertEqual(len(h18.GRID), 3)
        self.assertEqual(h18.MAXIT, 300)
        self.assertNotIn('tage_s_h1', h18.GCOLS)

    def test_sampling_is_registered_or_rule(self):
        z = np.array([.1, .1, 1.5, 1.5, 1.5, 2.1])
        clock = np.array([50, 5, 20, 50, 5, 5])
        np.testing.assert_array_equal(h18.keep_rule(z, clock, False), [1, 0, 1, 1, 0, 1])

    def test_symmetric_ols_and_missing_features(self):
        rng = np.random.default_rng(41)
        f = {'sign': rng.choice([-1., 1.], 1000), 'level': rng.normal(2, 1, 1000)}
        f['level'][::9] = np.nan
        y = (2*f['sign']+.5*np.nan_to_num(f['level'], nan=2))[:, None]
        m = h18.fit_lin(f, y, ['sign', 'level'], {'sign'}, True)
        a = h18.pred_lin(m, f)
        b = h18.pred_lin(m, h18.mirror(f, {'sign'}))
        np.testing.assert_allclose(a, -b, atol=1e-12, rtol=0)
        even = [i for i, name in enumerate(m['coef_names']) if name != 'sign']
        self.assertTrue((m['beta'][even] == 0).all())

    def test_task_graph_has_no_duplicate_writers_or_missing_dependencies(self):
        records = adapter.tasks('GM', ['2021-01'])
        ids = {r['id'] for r in records}
        outputs = [o for r in records for o in r['outputs']]
        self.assertEqual(len(outputs), len(set(outputs)))
        self.assertTrue(all(set(r['dependencies']) <= ids for r in records))
        self.assertTrue(all(isinstance(r['argv'], list) for r in records))
        self.assertIn('tree-reduce', next(r for r in records if r['id']=='mlp-post-0')['dependencies'])

    def test_general_tasks_include_all_training_months(self):
        result = subprocess.run([sys.executable, str(HERE/'adapter.py'), 'G', '--tasks'],
                                text=True, capture_output=True, check=True)
        records = json.loads(result.stdout)
        self.assertEqual(len(records), 72)
        self.assertEqual(records[0]['id'], 'G-2020-01')
        self.assertEqual(records[-1]['id'], 'G-2025-12')

    def test_cached_histogram_matches_standard_sklearn(self):
        sys.path.append(str(PACKAGE/'code/03_features_models/general23'))
        from cached_hist import CachedHistGradientBoostingRegressor
        from sklearn.ensemble import HistGradientBoostingRegressor
        rng = np.random.default_rng(42)
        x = rng.normal(size=(1000, 4))
        x[::13, 1] = np.nan
        y = np.nan_to_num(x[:, 1])**2 + x[:, 0]
        params = dict(max_leaf_nodes=16, max_depth=6, learning_rate=.08,
                      min_samples_leaf=20, l2_regularization=100,
                      early_stopping=False, random_state=20261204)
        cached = CachedHistGradientBoostingRegressor(**params, max_iter=10, warm_start=True)
        cached.fit(x, y)
        cached.set_params(max_iter=20)
        cached.fit(x, y)
        standard = HistGradientBoostingRegressor(**params, max_iter=20).fit(x, y)
        np.testing.assert_array_equal(cached.predict(x), standard.predict(x))

    def test_reduction_includes_single_digit_tasks_and_excludes_details(self):
        import pandas as pd
        for package in ['general_v18', 'general23']:
            path = PACKAGE/'code/03_features_models'/package/'merge18.py'
            spec = importlib.util.spec_from_file_location('reduce_'+package, path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            with tempfile.TemporaryDirectory() as directory:
                module.B = Path(directory)
                folder = module.B/'metrics/period'
                folder.mkdir(parents=True)
                for k in [0, 1, 9, 10, 63]:
                    pd.DataFrame({'task': [k]}).to_csv(folder/f'{k}.csv', index=False)
                    pd.DataFrame({'task': [-1]}).to_csv(folder/f'{k}_details.csv', index=False)
                result = module.cat('metrics/period/[0-9]*.csv')
                self.assertEqual(set(result.task), {0, 1, 9, 10, 63})


if __name__ == '__main__':
    unittest.main()
