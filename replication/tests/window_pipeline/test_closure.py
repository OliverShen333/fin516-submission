"""Small source-only checks, safe on the login node."""
import ast
from pathlib import Path
import re
import unittest

PACKAGE = Path(__file__).resolve().parents[2]
DIRECTORIES = ['02_events/missing_v4', '02_events/events_v12', '02_events/convergence_v12',
               '03_features_models/collinearity_v6', 'driver_v8', 'regime_v9', 'ic_v11', 'monthly_v10']


class Closure(unittest.TestCase):
    def test_sources_are_portable_and_static(self):
        for directory in DIRECTORIES:
            for path in (PACKAGE/'code'/directory).rglob('*.py'):
                with self.subTest(path=str(path)):
                    source = path.read_text()
                    tree = ast.parse(source, filename=str(path))
                    self.assertIsNone(re.search('/'+r'home/|/'+r'scratch/network/|[\u4e00-\u9fff]', source))
                    for node in ast.walk(tree):
                        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                            self.assertNotIn(node.func.id, ['exec', 'eval', '__import__'])
                        if isinstance(node, ast.Import):
                            self.assertFalse(any(n.name == 'importlib' for n in node.names))

    def test_estimators_do_not_fit_at_import(self):
        for relative in ['driver_v8/refit.py', 'regime_v9/signal_wf_v9.py',
                         '02_events/missing_v4/signal_wf_v4.py', '02_events/missing_v4/signal_wf_v3_fast.py',
                         '03_features_models/collinearity_v6/signal_wf_v6.py']:
            tree = ast.parse((PACKAGE/'code'/relative).read_text())
            for node in tree.body:
                if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
                    self.assertFalse(isinstance(node.value.func, ast.Name) and node.value.func.id == 'main')


if __name__ == '__main__':
    unittest.main()
