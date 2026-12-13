"""Exercise the aggregate decision without importing its filesystem-backed inputs."""
import ast
from pathlib import Path
import unittest

source = Path(__file__).resolve().parents[2] / 'code/03_features_models/lasso_v16/aggregate.py'
tree = ast.parse(source.read_text())
decision = next(f for f in tree.body if isinstance(f, ast.FunctionDef) and f.name == 'prediction_lists')
exec(compile(ast.Module([decision], []), str(source), 'exec'))


class PredictionLists(unittest.TestCase):
    def test_post_registration_candidate_preserves_order_and_empty_rolling_lists(self):
        registered, rolling = [], []
        candidate = ['s1_1s', 'p1_1s', 'p4_1s', 'p5_1s', 'log_D']
        core, sensitivity, note = prediction_lists(registered, [], rolling, candidate)
        self.assertEqual((core, sensitivity), (candidate, candidate))
        self.assertEqual((registered, rolling), ([], []))
        self.assertTrue(note['candidate_used_for_prediction'].startswith('tierB_2020only'))

    def test_preserve_priority(self):
        self.assertEqual(prediction_lists(['a'], ['b'], ['c'], ['d']), (['a'], ['b'], {}))
        self.assertEqual(prediction_lists([], [], ['c'], ['d']), (['c'], ['d'], {}))

    def test_no_candidate(self):
        with self.assertRaisesRegex(ValueError, 'prediction features'):
            prediction_lists([], [], [], [])
