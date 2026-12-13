import ast
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import analytic


class AnalyticChecks(unittest.TestCase):
    def test_failure_9(self):
        path = ROOT / 'code/03_features_models/rerun23_models/common.py'
        # Load only the comparison: the research module initializes run paths.
        fn = next(n for n in ast.parse(path.read_text()).body
                  if isinstance(n, ast.FunctionDef) and n.name == 'compare_frames')
        with tempfile.TemporaryDirectory() as tmp:
            env = dict(np=np, pd=pd, parity=analytic, OUT=Path(tmp))
            exec(compile(ast.Module([fn], []), str(path), 'exec'), env)
            (Path(tmp) / 'checks').mkdir()
            values = np.array([16478220.665979553, 21785858.528618574, 22575869.402967006,
                               14313424.562592985, 14425188.797686607, 8e6, 2.3e7])
            old = pd.DataFrame(dict(row=range(len(values)), sse=values, n=200000000.,
                                    number=2**60, label='01', missing=np.nan))
            new = old.copy()
            new.sse = np.nextafter(values, np.inf)
            self.assertTrue(((new.sse-old.sse)[:5] > 1e-9).all())
            def compare(frame):
                return env['compare_frames'](frame, old, ['row'], old.columns[1:], 'age')
            self.assertTrue(compare(new))
            for col, value in [('sse', values[0]*1.000001), ('n', 200000001.),
                               ('number', 2**60+1), ('label', '1'), ('missing', 0.)]:
                bad = new.copy()
                bad.loc[0, col] = value
                self.assertFalse(compare(bad), col)

    def test_boundaries(self):
        self.assertTrue(analytic.matches(0., 1e-9))
        self.assertTrue(analytic.matches(0., 3e-7, atol=5.00001e-7))
        self.assertFalse(analytic.matches(0., 2e-9))
        self.assertFalse(analytic.matches(2e8, 2e8+1, column='event_id'))
        self.assertFalse(analytic.matches([np.inf], [-np.inf]))
        self.assertTrue(analytic.matches([np.inf], [np.inf]))
        self.assertFalse(analytic.matches([np.nan, 0.], [0., np.nan]))
        self.assertTrue(analytic.matches(np.array(['x', None], object), np.array(['x', None], object)))
        self.assertFalse(analytic.matches(2e7, np.nextafter(2e7, np.inf), atol=1e-12, rtol=0))

    def test_stage_verdicts(self):
        # Exercise each call with its actual selectors, including the duplicate
        # metric templates, without importing Slurm jobs that run at top level.
        tested = set()
        for path in (ROOT / 'code').rglob('*.py'):
            text = path.read_text()
            if 'import analytic as _parity' not in text:
                continue
            calls = [n for n in ast.walk(ast.parse(text)) if isinstance(n, ast.Call)
                     and ast.unparse(n.func) in ('_parity.close', '_parity.matches')]
            self.assertTrue(calls, path)
            tested.add(path.parent.name)
            for call in calls:
                expr = compile(ast.Expression(call), str(path), 'eval')
                for c, value, expected in [('sse', np.nextafter(2e7, np.inf), True),
                                           ('sse', 20000020., False), ('sse', np.nan, False),
                                           ('n', 200000001., False)]:
                    if c == 'n' and 'h1 duplicate metric' in text:
                        continue
                    x, y = (2e8 if c == 'n' else 2e7), value
                    z = {c+'_new': x, c+'_old': y}
                    env = dict(_parity=analytic, a={c:x}, b={c:y}, x=x, y=y,
                               old={c:x}, new={c:y}, actual={c:x}, ref={c:y},
                               z=z, r=z, metric=c, c=c, col=c, tol=1e-9)
                    if c == 'n' and not any(k.arg == 'column' for k in call.keywords) and not any(isinstance(a, ast.Subscript) and ast.unparse(a.slice) in ('c', 'col', 'metric') for a in call.args):
                        continue   # whole-array comparison of a measure held in local variables: the count case does not apply
                    try:
                        verdict = bool(eval(expr, env))
                    except (NameError, TypeError, KeyError, AttributeError, IndexError):
                        # These calls compare whole arrays held in local variables of a Slurm job. Replace the
                        # array operands by the scalar pair of this case and keep the call's own keywords.
                        scalar = ast.Call(func=call.func, args=[ast.Name('x', ast.Load()), ast.Name('y', ast.Load())], keywords=call.keywords)
                        verdict = bool(eval(compile(ast.Expression(ast.fix_missing_locations(scalar)), str(path), 'eval'), env))
                    self.assertEqual(verdict, expected, (path, c, value))
        self.assertTrue({'missing_v4', 'collinearity_v6', 'regime_v9', 'rerun23_lead',
                         'oos2026', 'referee_pkg2', 'supp23'} <= tested)
