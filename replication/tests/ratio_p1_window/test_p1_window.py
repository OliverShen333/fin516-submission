"""ratio_robust.finalize compared its P1 (paper window, 2021-01-01 start) with the sensitivity P1 (2020-01-01 start).

The private flow ran finish.py after compute.py: it renames the 2020 window to P1_legacy2020 and stores the paper window as P1.
The public port had no finish.py, so label_catchup.csv still held the 2020 window under the name P1.
"""
import ast
import importlib.util
import os
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

P = Path(__file__).resolve().parents[2]
SENS = P / 'code/05_sensitivity/sensitivity'
RATIO = P / 'code/05_sensitivity/ratio_robust'


def literal(path, name):
    """The literal value assigned to a module-level name (dict of tuples or strings)."""
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise KeyError(name)


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class WindowDefinitions(unittest.TestCase):
    def test_ratio_robust_and_sensitivity_name_different_p1_windows_and_finish_reconciles_them(self):
        ratio = literal(RATIO / 'compute.py', 'PERIODS')
        sens = literal(SENS / 'compute.py', 'PERIODS')
        self.assertEqual(ratio['P1'], ('2021-01-01', '2022-07-08'))
        self.assertEqual(sens['P1'], ('2020-01-01', '2022-07-08'))
        for period in ['P2', 'P3a', 'P3b', 'P3c', '2026']:
            self.assertEqual(ratio[period], sens[period], period)
        sys.path.insert(0, str(SENS))
        try:
            import p1_window
        finally:
            sys.path.remove(str(SENS))
        self.assertEqual(p1_window.PAPER_P1, ratio['P1'])

    def test_ratio_robust_finalize_uses_the_paper_window_and_compares_counts_exactly(self):
        text = (RATIO / 'finalize.py').read_text()
        self.assertIn("'P1': ('2021-01-01', '2022-07-08')", text)
        self.assertIn("tolerance=1e-09", text)  # unchanged strict tolerance for every column, counts included
        self.assertIn("ref.period.eq(row.period)", text)  # compares by name: the name must mean the same window

    def test_every_writer_of_the_label_tables_is_planned_before_ratio_robust_finalize(self):
        import json
        writers = json.loads((P / 'pipeline/result_writers.json').read_text())
        for name in ['label_catchup', 'label_composition']:
            stage, source, marker = writers[f'2026-12-06_sensitivity/tables/{name}.csv']
            self.assertEqual((stage, source), ('S2', 'code/05_sensitivity/sensitivity/finish_chain.py'))
            self.assertIn(marker, (P / source).read_text())
        chain = (SENS / 'finish_chain.py').read_text()
        order = [chain.index(x) for x in ("'finish.py'", "'closeout.py'", "'finalize.py'")]
        self.assertEqual(order, sorted(order))
        mapping = json.loads((P / 'source_map.json').read_text())
        for name in ['finish', 'closeout']:
            self.assertEqual(mapping[f'results/2026-12-06_sensitivity/{name}.py'], f'code/05_sensitivity/sensitivity/{name}.py')


class PaperWindowRows(unittest.TestCase):
    """The real compute.py kernels on a small synthetic event table covering both window definitions."""

    @classmethod
    def setUpClass(cls):
        os.environ.setdefault('SLURM_JOB_ID', '1')
        sys.path.insert(0, str(SENS))
        cls.calc = load('sens_compute', SENS / 'compute.py')
        cls.calc.initialize()
        cls.calc.cv['REPS'] = 25
        cls.p1_window = load('p1_window', SENS / 'p1_window.py')
        rng = np.random.default_rng(7)
        days = pd.date_range('2020-02-01', '2026-11-30', freq='D')
        n = 9000
        day = rng.choice(days.strftime('%Y-%m-%d').to_numpy(), n)
        e = pd.DataFrame(dict(event_id=np.arange(n), day=day, q=rng.uniform(0, 1, n), D=rng.uniform(1, 5, n),
                              CS=rng.normal(1, 1, n), CP=rng.normal(0.5, 1, n)))
        e['month'] = e.day.str[:7]
        e['driver'] = cls.calc.labels(e.q.to_numpy(), 'main')
        cls.e = e.sort_values('day', kind='stable').reset_index(drop=True)
        cls.calc.SOURCESETS.update({'events_' + m: ['/events/' + m] for m in cls.e.month.unique()})

    @classmethod
    def tearDownClass(cls):
        sys.path.remove(str(SENS))

    def tables(self):
        self.calc.SOURCESETS.update({'events_' + m: ['/events/' + m] for m in self.e.month.unique()})
        c, f = self.calc.conv_rows(self.e, 'main')
        srcs = pd.DataFrame([dict(source_set=k, paths=__import__('json').dumps(v)) for k, v in self.calc.SOURCESETS.items()])
        return pd.DataFrame(c), pd.DataFrame(f), srcs

    @staticmethod
    def ratio_robust_n(e, driver):
        """n and sum of D of the ratio_robust window, computed directly from the events."""
        z = e[e.day.ge('2021-01-01') & e.day.lt('2022-07-08') & e.driver.eq(driver)]
        return len(z), z.D.sum()

    def test_sensitivity_p1_is_not_the_ratio_robust_p1_and_the_strict_check_fails_on_it(self):
        _, f, _ = self.tables()
        for driver in ['perp_dominant', 'spot_dominant']:
            n, total = self.ratio_robust_n(self.e, driver)
            row = f[(f.period == 'P1') & (f.driver == driver)].iloc[0]
            self.assertNotEqual(row.n, n)  # the failure of bda302d: the same name, a larger window
            self.assertGreater(row.n, n)
            self.assertGreater(row.sum_D, total)

    def test_paper_p1_equals_the_ratio_robust_window_and_keeps_the_legacy_rows(self):
        c, f, srcs = self.tables()
        before_f = f.copy()
        c2, f2, srcs2, window = self.p1_window.paper_p1(self.calc, self.e, c, f, srcs)
        for driver in ['perp_dominant', 'spot_dominant']:
            n, total = self.ratio_robust_n(self.e, driver)
            row = f2[(f2.period == 'P1') & (f2.driver == driver)].iloc[0]
            self.assertEqual(row.n, n)  # strict, as in ratio_robust.finalize
            self.assertAlmostEqual(row.sum_D, total, places=6)  # float summation order only; the count above is exact
            self.assertEqual(row.source_set, 'event_period_P1_2021')
            legacy = f2[(f2.period == 'P1_legacy2020') & (f2.driver == driver)].iloc[0]
            old = before_f[(before_f.period == 'P1') & (before_f.driver == driver)].iloc[0]
            self.assertEqual((legacy.n, legacy.sum_D, legacy.F_ratio), (old.n, old.sum_D, old.F_ratio))
        # every other period is untouched, and the row counts grow by exactly the legacy rows
        other = [p for p in before_f.period.unique() if p != 'P1']
        pd.testing.assert_frame_equal(f2[f2.period.isin(other)].reset_index(drop=True), before_f[before_f.period.isin(other)].reset_index(drop=True))
        # the test tables hold the main threshold only; the paper window is rebuilt for all four thresholds
        self.assertEqual(len(f2), len(before_f) + 8)
        self.assertEqual(len(c2), len(c) + 12)
        self.assertIn('event_period_P1_2021', set(srcs2.source_set))
        main = window[window.threshold == 'main']
        self.assertEqual(len(main), 2)
        self.assertTrue((main.F_ratio_difference != 0).all())
        self.assertEqual(self.calc.PERIODS['P1'][0], '2020-01-01')  # the module state is restored

    def test_a_second_pass_is_refused(self):
        c, f, srcs = self.tables()
        c2, f2, srcs2, _ = self.p1_window.paper_p1(self.calc, self.e, c, f, srcs)
        with self.assertRaises(AssertionError):
            self.p1_window.paper_p1(self.calc, self.e, c2, f2, srcs2)


STUB_CONFIG = '''
import os
from pathlib import Path
PACKAGE_DIR = Path(__file__).resolve().parent
def resolve(kind, suffix=''):
    return str(Path(os.environ['STUB_ROOT']) / kind / suffix)
'''


class Chain(unittest.TestCase):
    """finish_chain.py with stub steps: all three steps, or the rewritten tables are put back."""

    def build(self, tmp, finalize_exit):
        package = tmp / 'package'
        (package / 'code/05_sensitivity/sensitivity').mkdir(parents=True)
        (package / 'code/05_sensitivity/ratio_robust').mkdir(parents=True)
        (package / 'config.py').write_text(STUB_CONFIG)
        chain = package / 'code/05_sensitivity/sensitivity'
        (chain / 'finish_chain.py').write_text((SENS / 'finish_chain.py').read_text())
        tables = tmp / 'root/repo/results/2026-12-06_sensitivity/tables'
        tables.mkdir(parents=True)
        work = tmp / 'root/data/derived/signal_dataset_v1/wf_v32_sensitivity'
        work.mkdir(parents=True)
        for name in ['label_composition', 'label_catchup', 'source_sets', 'baseline_reconciliation', 'code_manifest']:
            (tables / (name + '.csv')).write_text('old ' + name)
        header = 'import os\nfrom pathlib import Path\nT = Path(os.environ["STUB_ROOT"]) / "repo/results/2026-12-06_sensitivity/tables"\n'
        (chain / 'finish.py').write_text(header + 'for n in ["label_composition", "label_catchup", "source_sets", "baseline_reconciliation"]:\n    (T / (n + ".csv")).write_text("new " + n)\n(T / "P1_window_comparison.csv").write_text("window")\n')
        (chain / 'closeout.py').write_text(header + '(T / "code_manifest.csv").write_text("new code_manifest")\n')
        (package / 'code/05_sensitivity/ratio_robust/finalize.py').write_text(header + f'assert (T / "label_catchup.csv").read_text() == "new label_catchup"\nraise SystemExit({finalize_exit})\n')
        return package, tables, work

    def run_chain(self, package, tmp):
        env = dict(os.environ, STUB_ROOT=str(tmp / 'root'), SLURM_JOB_ID='1', PYTHONDONTWRITEBYTECODE='1')
        env['STUB_ROOT'] = str(tmp / 'root')
        (tmp / 'root/repo').mkdir(parents=True, exist_ok=True)
        return subprocess.run([sys.executable, str(package / 'code/05_sensitivity/sensitivity/finish_chain.py')], env=env, text=True, capture_output=True)

    def test_success_keeps_the_rewritten_tables_and_removes_the_copy(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            package, tables, work = self.build(tmp, 0)
            result = self.run_chain(package, tmp)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual((tables / 'label_catchup.csv').read_text(), 'new label_catchup')
            self.assertEqual((tables / 'code_manifest.csv').read_text(), 'new code_manifest')
            self.assertFalse((work / 'finish_backup').exists())

    def test_a_failing_last_step_puts_every_rewritten_table_back_byte_for_byte(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            package, tables, work = self.build(tmp, 3)
            result = self.run_chain(package, tmp)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('RESTORED', result.stdout)
            for name in ['label_composition', 'label_catchup', 'source_sets', 'baseline_reconciliation', 'code_manifest']:
                self.assertEqual((tables / (name + '.csv')).read_text(), 'old ' + name, name)
            self.assertFalse((work / 'finish_backup').exists())

    def test_a_copy_left_by_a_killed_attempt_is_put_back_before_the_next_start(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            package, tables, work = self.build(tmp, 0)
            backup = work / 'finish_backup'
            backup.mkdir()
            for name in ['label_composition', 'label_catchup', 'source_sets', 'baseline_reconciliation', 'code_manifest']:
                (backup / (name + '.csv')).write_text('old ' + name)
                (tables / (name + '.csv')).write_text('half written ' + name)
            result = self.run_chain(package, tmp)
            self.assertEqual(result.returncode, 0, result.stderr)  # finish.py then ran on the restored state
            self.assertEqual((tables / 'label_catchup.csv').read_text(), 'new label_catchup')
            self.assertFalse(backup.exists())


class Plan(unittest.TestCase):
    def test_recorded_indices_do_not_shift_and_task_281_runs_the_chain(self):
        sys.path[:0] = [str(P / 'pipeline'), str(P)]
        try:
            import sensitivity_tasks
            tasks = sensitivity_tasks.records('S2')
        finally:
            del sys.path[:2]
        self.assertTrue(all(t['id'].rsplit('.', 1)[1] == str(i) for i, t in enumerate(tasks)))
        names = {i: t['id'] for i, t in enumerate(tasks) if 272 <= i <= 283}
        self.assertEqual(names[272], 'sensitivity.compute.272')
        self.assertEqual(names[273], 'sensitivity.leader_P1.273')
        self.assertEqual(names[281], 'ratio_robust.finalize.281')
        self.assertEqual(names[282], 'od_interact.run.282')
        self.assertEqual(tasks[281]['commands'], [['code/05_sensitivity/sensitivity/finish_chain.py']])
        self.assertEqual(tasks[281]['depends'], ['ratio_robust.compute.280'])
        self.assertEqual(tasks[273]['commands'], [['code/05_sensitivity/sensitivity/leader_P1.py']])
        self.assertEqual(len(tasks), 650)


if __name__ == '__main__':
    unittest.main()
