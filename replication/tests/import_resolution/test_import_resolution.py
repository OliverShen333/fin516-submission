"""no import resolves to a file the author did not mean.

Synthetic packages for the resolver itself, then the real package: no unreviewed collision, the two families that failed are fixed,
and the launcher refuses a collision before any submission.
"""
import json
import shutil
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
PACKAGE = HERE.parents[1]
sys.path.insert(0, str(PACKAGE / 'pipeline'))
import import_resolution as ir  # noqa: E402

HEADER = '''import sys as _s
from pathlib import Path as _P
_pkg = next(p for p in _P(__file__).resolve().parents if (p / "config.py").is_file())
_s.path.insert(0, str(_pkg))
import config
'''


def build(files):
    root = Path(tempfile.mkdtemp())
    (root / 'config.py').write_text('X = 1\n')
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(text))
    return root


def run(root, entry):
    simulation = ir.Simulation(root, entry)
    return simulation.run()


def bad(findings):
    return [f for f in ir.problems(findings)]


class Resolver(unittest.TestCase):
    def tearDown(self):
        for root in getattr(self, 'roots', []):
            shutil.rmtree(root, ignore_errors=True)

    def make(self, files):
        root = build(files)
        self.roots = getattr(self, 'roots', []) + [root]
        return root

    def test_failure_18_shape_is_a_conflict(self):
        """The family entry file `pipeline.py` and the repository package `pipeline/`: a sibling gets the package."""
        root = self.make({'pipeline/__init__.py': 'BASE = 0\n',
                          'fam/pipeline.py': HEADER + 'BASE = 1\nfrom models import f\n',
                          'fam/models.py': 'from pipeline import BASE\ndef f(): pass\n'})
        found = bad(run(root, 'fam/pipeline.py'))
        self.assertEqual([(f['module'], f['status'], f['resolved'], f['intended']) for f in found],
                         [('pipeline', 'conflict', 'pipeline/__init__.py', 'fam/pipeline.py')])

    def test_renamed_entry_has_no_collision(self):
        root = self.make({'pipeline/__init__.py': 'BASE = 0\n',
                          'fam/fam_pipeline.py': HEADER + 'BASE = 1\nfrom models import f\n',
                          'fam/models.py': 'from fam_pipeline import BASE\ndef f(): pass\n'})
        self.assertEqual(bad(run(root, 'fam/fam_pipeline.py')), [])

    def test_header_modules_of_the_package_root_are_not_a_problem(self):
        root = self.make({'analytic.py': 'A = 1\n', 'fam/run.py': HEADER + 'import analytic\nimport numpy\n'})
        self.assertEqual(bad(run(root, 'fam/run.py')), [])

    def test_a_family_file_named_like_a_root_module_is_found(self):
        root = self.make({'analytic.py': 'A = 1\n', 'fam/analytic.py': 'B = 2\n', 'fam/run.py': HEADER + 'import analytic\n'})
        found = bad(run(root, 'fam/run.py'))
        self.assertEqual([(f['module'], f['status'], f['kind']) for f in found], [('analytic', 'conflict', 'root')])

    def test_function_level_import_is_resolved_with_the_final_path(self):
        root = self.make({'pipeline/__init__.py': '', 'fam/entry.py': HEADER + 'def go():\n    from pipeline import X\n',
                          'fam/pipeline.py': 'X = 1\n'})
        found = bad(run(root, 'fam/entry.py'))
        self.assertEqual([(f['module'], f['scope'].startswith('function')) for f in found], [('pipeline', True)])

    def test_two_directories_on_the_path_with_one_name_are_ambiguous(self):
        root = self.make({'a/common.py': 'A=1\n', 'b/common.py': 'B=1\n',
                          'a/run.py': HEADER + 'import sys\nsys.path.insert(0, str(_pkg / "b"))\nimport common\n'})
        found = bad(run(root, 'a/run.py'))
        self.assertEqual([(f['module'], f['status']) for f in found], [('common', 'ambiguous')])  # b is first (inserted on purpose) but a/common.py competes

    def test_cached_module_of_another_directory_is_a_conflict(self):
        root = self.make({'a/common.py': 'A=1\n', 'b/common.py': 'B=1\n',
                          'a/run.py': HEADER + 'import sys\nsys.path.insert(0, str(_pkg / "a"))\nimport common\nsys.path.insert(0, str(_pkg / "b"))\nimport other\n',
                          'b/other.py': 'import common\n'})
        found = bad(run(root, 'a/run.py'))
        self.assertTrue(any(f['module'] == 'common' and f['importer'] == 'b/other.py' for f in found), found)

    def test_dotted_import_of_a_plain_module_is_a_conflict(self):
        root = self.make({'fam/pipeline.py': 'X = 1\n', 'fam/run.py': 'import sys\nfrom pipeline.protocol import Y\n'})
        found = bad(run(root, 'fam/run.py'))
        self.assertEqual([f['status'] for f in found], ['conflict'])

    def test_source_map_layout_directory_is_followed(self):
        root = self.make({'source_map.json': json.dumps({'code/fam/helper.py': 'code/05/fam/helper.py'}),
                          'code/05/fam/helper.py': 'H = 1\n',
                          'code/05/fam/run.py': HEADER + 'from pathlib import Path\nBASE = Path(config.resolve("repo", ""))\n'
                                                'import sys\nsys.path.insert(0, str(BASE / "code/fam"))\nimport helper\n'})
        findings = run(root, 'code/05/fam/run.py')
        self.assertEqual(bad(findings), [])
        self.assertTrue(any(f['module'] == 'helper' and f['resolved'] == 'code/05/fam/helper.py' for f in findings))

    def test_layout_paper_directory_holds_no_shipped_file(self):
        """cumret/compute.py looked for figstyle below the layout's paper/: that directory is the run's writable paper directory."""
        root = self.make({'source_map.json': json.dumps({'paper/figures/figstyle.py': 'code/06/figures/figstyle.py'}),
                          'code/06/figures/figstyle.py': 'S = 1\n',
                          'code/04/fam/run.py': HEADER + 'from pathlib import Path\nBASE = Path(config.resolve("repo", ""))\n'
                                                'def plot():\n    import sys\n    sys.path.insert(0, str(BASE / "paper/figures"))\n    import figstyle\n'})
        found = bad(run(root, 'code/04/fam/run.py'))
        self.assertEqual([(f['module'], f['status']) for f in found], [('figstyle', 'unresolved')])

    def test_cumret_takes_figstyle_from_the_shipped_figure_code(self):
        text = (PACKAGE / 'code/04_trading/cumret/compute.py').read_text()
        self.assertNotIn("BASE/'paper/figures'", text)
        self.assertIn("code/06_paper_assets/figures", text)
        hits = [f for f in ir.analyse(PACKAGE, {'code/04_trading/cumret/compute.py': ['cumret']})[0] if f['module'] == 'figstyle']
        self.assertEqual([(h['resolved'], h['status']) for h in hits], [('code/06_paper_assets/figures/figstyle.py', 'ok')])

    def test_try_except_import_fallback_is_not_unresolved(self):
        root = self.make({'fam/other.py': 'X=1\n', 'fam/run.py': 'try:\n    from pipeline.thing import X\nexcept ImportError:\n    from other import X\n'})
        self.assertEqual(bad(run(root, 'fam/run.py')), [])


class RealPackage(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.entries = ir.entry_scripts(PACKAGE)
        cls.findings, cls.dynamic, cls.unevaluated = ir.analyse(PACKAGE, cls.entries)

    def test_every_script_the_stages_run_is_covered(self):
        import path_preflight as pp
        _graph, plan = pp.plan_tasks(PACKAGE)
        needed = {c[0] for task in plan for c in task['commands']}
        self.assertFalse(needed - set(self.entries), sorted(needed - set(self.entries)))
        self.assertGreater(len(self.entries), 150)
        self.assertGreater(len(self.findings), 1000)

    def test_no_unreviewed_collision(self):
        self.assertEqual([ir.describe(f) for f in ir.unreviewed(self.findings, PACKAGE)], [])

    def test_failed_families_import_their_own_modules(self):
        for family, module in (('event_def_sens', 'event_def_pipeline'), ('ffill_entry', 'ffill_pipeline')):
            self.assertTrue((PACKAGE / 'code/05_sensitivity' / family / (module + '.py')).is_file())
            self.assertFalse((PACKAGE / 'code/05_sensitivity' / family / 'pipeline.py').exists())
            hits = [f for f in self.findings if f['module'] == module]
            self.assertTrue(hits, module)
            for hit in hits:
                self.assertEqual(hit['resolved'], f'code/05_sensitivity/{family}/{module}.py')
                self.assertEqual(hit['status'], 'ok')

    def test_no_family_file_is_named_like_a_module_of_the_package_root(self):
        """A file with the name of a top-level module of the package root, or of the pipeline package, can shadow it or be shadowed."""
        reserved = {p.stem for p in PACKAGE.glob('*.py')} | {'pipeline'}
        reviewed_dirs = {'code/03_features_models/final23_models', 'code/03_features_models/oos2026', 'code/04_trading/delay23', 'code/driver_v8'}
        offenders = []
        for path in (PACKAGE / 'code').rglob('*.py'):
            if path.stem in reserved and str(path.parent.relative_to(PACKAGE)) not in reviewed_dirs:
                offenders.append(str(path.relative_to(PACKAGE)))
        self.assertEqual(offenders, [])

    def test_reviewed_entries_have_a_reason_and_match(self):
        for entry in ir.load_reviewed(PACKAGE):
            self.assertGreater(len(entry['reason']), 40, entry)
        stale = ir.static_errors(PACKAGE)
        self.assertEqual(stale, [])

    def test_a_new_collision_is_refused(self):
        """Put a family file `pipeline.py` back next to a sibling that imports it: the gate and the launcher check both refuse."""
        work = Path(tempfile.mkdtemp())
        try:
            copy = work / 'pkg'
            shutil.copytree(PACKAGE, copy, ignore=shutil.ignore_patterns('wheelhouse*', '__pycache__', 'stored_results', 'paper', 'tests'))
            family = copy / 'code/05_sensitivity/ffill_entry'
            shutil.copy(family / 'ffill_pipeline.py', family / 'pipeline.py')
            (family / 'evaluate.py').write_text((family / 'evaluate.py').read_text().replace('from ffill_pipeline import *', 'from pipeline import *'))
            errors = ir.static_errors(copy)
            self.assertTrue(any('ffill_entry/evaluate.py' in e and 'pipeline' in e and e.startswith('conflict') for e in errors), errors)
            refused = ir.launch_findings(copy, {'S2'})
            self.assertTrue(any(f['importer'].endswith('ffill_entry/evaluate.py') for f in refused))
            self.assertFalse(any(f['importer'].endswith('event_def_sens/models.py') for f in refused))
        finally:
            shutil.rmtree(work, ignore_errors=True)


if __name__ == '__main__':
    unittest.main()
