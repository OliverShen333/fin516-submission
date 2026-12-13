"""Numerical vs infrastructure source binding, per-stage scoping, --rerun-stages and --adopt-source-change.

The launcher runs for real (main()) against the fake sbatch/squeue/sacct shim of the launcher concurrency tests, with the package
copied to a temporary directory so that source files can be edited.
"""
import contextlib
import hashlib
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

PACKAGE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PACKAGE / 'pipeline'))
sys.path.insert(0, str(PACKAGE / 'tests/launcher_concurrency'))
import integrated_runner as ir  # noqa: E402
import source_scope as ss  # noqa: E402
import source_binding as sb  # noqa: E402
import test_launcher_concurrency as fx2  # noqa: E402

STAGES = 'R,D,E_features'
D_ONLY = 'code/01_data/legacy/all_month_prices.py'      # in the scope of D only
R_FILE = 'code/01_data/raw_inputs.py'                   # in the scope of R and D
E_ONLY = 'code/02_events/legacy/stage2_rms_full.py'     # in the scope of E_features only (of these three)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class ScopeTests(unittest.TestCase):
    def test_closure_of_every_stage_stays_inside_its_declared_scope(self):
        document = ss.scopes(PACKAGE)
        for stage in document['stages']:
            files = set(ss.scope_files(stage, PACKAGE))
            reached = ss.closure(PACKAGE, [f for f in files if f.endswith('.py')], document['dispatchers'])
            # The standalone paper tool also offers stored replay and optional PDF
            # comparison. Production A calls the rerun mode without a reference PDF.
            standalone_paper_helpers = {'rebuild_ledger.py', 'compare_paper_build.py'} if stage == 'A' else set()
            self.assertEqual(sorted(reached - files - standalone_paper_helpers), [],
                             f'{stage}: imports or path literals outside the declared roots')

    def test_every_stage_has_a_scope_and_numerical_files_exist(self):
        graph = json.loads((PACKAGE / 'pipeline/stages.json').read_text())['stages']
        document = ss.scopes(PACKAGE)
        self.assertEqual(sorted(set(graph) - set(document['stages'])), [])
        for root in document['shared']:
            self.assertTrue((PACKAGE / root).exists(), root)
        for stage, roots in document['stages'].items():
            for root in roots:
                self.assertTrue((PACKAGE / root).exists(), f'{stage}: {root}')

    def test_infrastructure_and_numerical_sets_are_disjoint(self):
        numerical = ss.all_numerical_files(PACKAGE)
        infrastructure = set(ss.infrastructure_source(PACKAGE)['files'])
        self.assertEqual(numerical & infrastructure, set())
        for name in ['pipeline/task.py', 'pipeline/integrated_runner.py', 'pipeline/adapters.py', 'pipeline/receipt_outputs.py',
                     'pipeline/source_scope.py', 'pipeline/stages.json']:
            self.assertIn(name, infrastructure)
        for name in ['config.py', 'pipeline/protocol.py', 'pipeline/model_kernel.py', 'pipeline/protocol.json']:
            self.assertIn(name, numerical)
        self.assertTrue(any(n.startswith('tests/') for n in infrastructure))


class Binding(fx2.Base):
    @classmethod
    def setUpClass(cls):
        cls.pkg_dir = tempfile.mkdtemp()
        cls.pkg = Path(cls.pkg_dir) / 'replication'
        shutil.copytree(PACKAGE, cls.pkg, ignore=shutil.ignore_patterns('__pycache__', 'wheelhouse', '.git'))

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.pkg_dir, True)

    def setUp(self):
        super().setUp()
        # a pristine copy of the files this class edits
        self.saved = {}
        for name in [D_ONLY, R_FILE, E_ONLY, 'pipeline/task.py', 'config.py']:
            self.saved[name] = (self.pkg / name).read_bytes()
        self.addCleanup(self.restore)
        self.root.mkdir()
        (self.root / 'work/receipts').mkdir(parents=True)

    def restore(self):
        for name, content in self.saved.items():
            (self.pkg / name).write_bytes(content)

    def edit(self, name, text='\n# edited\n'):
        with (self.pkg / name).open('a') as stream:
            stream.write(text)

    def receipt(self, stage, fmt='current', **extra):
        """Write the receipt of stage `stage` as a task that ran on the current copy of the package."""
        task = dict(commands=[['code/placeholder.py']], payload=dict(stage=stage))
        record = dict(stage=stage, status='succeeded', task=task, outputs={},
                      protocol_sha256=digest(self.pkg / 'pipeline/protocol.json'), lock_sha256=digest(self.pkg / 'requirements.lock'))
        if fmt == 'current':
            record.update(numerical_source=ss.numerical_source(stage, self.pkg), infrastructure_source=ss.infrastructure_source(self.pkg))
        else:  # whole-tree *.py map of an earlier release
            record['source_sha256'] = {str(p.relative_to(self.pkg)): digest(p) for p in sorted(self.pkg.rglob('*.py')) if '__pycache__' not in p.parts}
        record.update(extra)
        (self.root / 'work/receipts' / f'{stage}.0.0.json').write_text(json.dumps(record))

    def write_receipts(self, fmt='current'):
        for stage in STAGES.split(','):
            self.receipt(stage, fmt)

    def run_launcher(self, *extra, dry=False, resume=True):
        argv = ['integrated_runner.py', '--run-root', str(self.root), '--raw-root', self.tmp, '--only', STAGES, *extra]
        if dry:
            argv.append('--dry-run')
        if resume:
            argv.append('--resume')

        def fake_records(stage, months, smoke):
            return [dict(id='0', commands=[['code/placeholder.py']], payload=dict(stage=stage))]
        env = {'PATH': f'{self.bin}{os.pathsep}{os.environ["PATH"]}', 'FAKE_SLURM': str(self.state_file), 'USER': 'tester'}
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.dict(os.environ, env), mock.patch.object(sys, 'argv', argv), mock.patch.object(ir, 'P', self.pkg),\
                mock.patch.object(ir, 'records', fake_records), mock.patch.object(ir.time, 'sleep', lambda s: None),\
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                ir.main()
                error = None
            except (RuntimeError, SystemExit) as exc:
                error = str(exc) + err.getvalue()
        items = [json.loads(line) for line in out.getvalue().splitlines() if line.startswith('{')]
        return error, {i['node'].split('.')[0]: i for i in items}, err.getvalue()

    def snapshot(self):
        return {str(p.relative_to(self.root)): p.stat().st_size for p in self.root.rglob('*') if p.is_file()}

    # ---- A: infrastructure never rejects ---------------------------------------------------------------
    def test_infrastructure_only_change_is_accepted_and_logged(self):
        self.write_receipts('current')
        self.edit('pipeline/task.py')
        error, items, err = self.run_launcher(dry=True)
        self.assertIsNone(error)
        self.assertTrue(all(items[s].get('reused_receipts') for s in STAGES.split(',')), items)
        self.assertIn('pipeline/task.py', err)
        error, items, err = self.run_launcher()
        self.assertIsNone(error)
        log = json.loads((self.root / 'work/source_change_log.json').read_text())
        kinds = [e['kind'] for e in log['events']]
        self.assertIn('infrastructure', kinds)
        event = [e for e in log['events'] if e['kind'] == 'infrastructure'][-1]
        self.assertIn('pipeline/task.py', event['files'])

    def test_receipts_record_both_hashes(self):
        self.write_receipts('current')
        record = json.loads((self.root / 'work/receipts/D.0.0.json').read_text())
        self.assertEqual(len(record['numerical_source']['sha256']), 64)
        self.assertEqual(len(record['infrastructure_source']['sha256']), 64)
        self.assertIn(D_ONLY, record['numerical_source']['files'])
        self.assertNotIn('pipeline/task.py', record['numerical_source']['files'])

    def test_older_format_receipts_are_accepted_with_a_log_line(self):
        self.write_receipts('older')
        self.edit('pipeline/task.py')       # a release that changes task.py and adds modules
        error, items, err = self.run_launcher(dry=True)
        self.assertIsNone(error)
        self.assertTrue(all(items[s].get('reused_receipts') for s in STAGES.split(',')), items)
        self.assertIn('older-format receipt(s) (whole-tree source hash) accepted', err)

    # ---- B: per-stage numerical scoping -----------------------------------------------------------------
    def test_numerical_change_of_one_stage_makes_only_it_and_downstream_stale(self):
        for fmt in ('current', 'older'):
            with self.subTest(fmt=fmt):
                self.write_receipts(fmt)
                self.edit(E_ONLY)
                error, items, err = self.run_launcher('--rerun-stages', 'E_features', dry=True)
                self.assertIsNone(error)
                self.assertTrue(items['R'].get('reused_receipts') and items['D'].get('reused_receipts'), items)
                self.assertFalse(items['E_features'].get('reused_receipts'))
                self.restore()

    def test_numerical_change_in_a_middle_stage_stales_it_and_what_follows(self):
        self.write_receipts('current')
        self.edit(D_ONLY)
        error, items, err = self.run_launcher('--rerun-stages', 'D', dry=True)
        self.assertIsNone(error)
        self.assertTrue(items['R'].get('reused_receipts'))
        self.assertFalse(items['D'].get('reused_receipts'))
        self.assertFalse(items['E_features'].get('reused_receipts'))   # downstream of D, whose own source did not change

    def test_shared_numerical_file_drift_affects_every_stage(self):
        self.write_receipts('current')
        self.edit('config.py', '\n# edited\n')
        error, items, err = self.run_launcher(dry=True)
        self.assertIn('Numerical source drifted', error)
        for stage in STAGES.split(','):
            self.assertIn(stage + ':', error)

    def test_drift_without_a_flag_stops_with_the_affected_stages(self):
        for fmt in ('current', 'older'):
            with self.subTest(fmt=fmt):
                self.write_receipts(fmt)
                self.edit(D_ONLY)
                error, items, err = self.run_launcher(dry=True)
                self.assertIn('Numerical source drifted', error)
                self.assertIn('D:', error)
                self.assertIn(D_ONLY, error)
                self.assertIn('E_features', error)           # listed as stale if D is rebuilt
                self.assertNotIn('\n  R:', error)
                self.restore()

    # ---- C: --rerun-stages and --adopt-source-change ----------------------------------------------------
    def test_rerun_stages_marks_downstream_and_submits_only_those(self):
        self.write_receipts('current')
        error, items, err = self.run_launcher('--rerun-stages', 'D')
        self.assertIsNone(error)
        submitted = [s['name'] for s in self.submitted()]
        self.assertEqual(sorted(submitted), ['fin516-D.0', 'fin516-E_features.0'])
        self.assertTrue(items['R'].get('reused_receipts'))
        log = json.loads((self.root / 'work/source_change_log.json').read_text())
        stale = [e for e in log['events'] if e['kind'] == 'stages_marked_stale'][0]
        self.assertEqual(stale['stale_stages'], ['D', 'E_features'])

    def test_rerun_stages_validates_names_and_requires_resume(self):
        self.write_receipts('current')
        error, _, _ = self.run_launcher('--rerun-stages', 'nope', dry=True)
        self.assertIn('Unknown --rerun-stages', error)
        error, _, _ = self.run_launcher('--rerun-stages', 'H13', dry=True)
        self.assertIn('outside this launch', error)
        error, _, _ = self.run_launcher('--rerun-stages', 'D', dry=True, resume=False)
        self.assertIn('apply to --resume', error)

    def test_adopt_requires_a_reason_and_is_recorded(self):
        self.write_receipts('current')
        self.edit(D_ONLY)
        old = ss.numerical_source('D', PACKAGE)['sha256']
        error, _, _ = self.run_launcher('--adopt-source-change', dry=True)
        self.assertIn('requires --source-change-reason', error)
        error, items, err = self.run_launcher('--adopt-source-change', '--source-change-reason', 'comment-only edit')
        self.assertIsNone(error)
        self.assertTrue(items['D'].get('reused_receipts'))
        log = json.loads((self.root / 'work/source_change_log.json').read_text())
        adopted = [e for e in log['events'] if e['kind'] == 'numerical_adopted']
        self.assertEqual([e['stage'] for e in adopted], ['D'])
        self.assertEqual(adopted[0]['reason'], 'comment-only edit')
        self.assertEqual(adopted[0]['files'], [D_ONLY])
        self.assertEqual(len(adopted[0]['old_sha256']), 64)
        self.assertNotEqual(adopted[0]['old_sha256'], adopted[0]['new_sha256'])
        self.assertEqual(adopted[0]['new_sha256'], ss.numerical_source('D', self.pkg)['sha256'])
        # an adoption is remembered: the next launch no longer stops
        error, items, err = self.run_launcher(dry=True)
        self.assertIsNone(error)
        # a further change is a new drift
        self.edit(D_ONLY, '\n# again\n')
        error, items, err = self.run_launcher(dry=True)
        self.assertIn('Numerical source drifted', error)

    def test_adopt_applies_only_to_stages_not_marked_for_rerun(self):
        self.write_receipts('current')
        self.edit(D_ONLY); self.edit(E_ONLY)
        error, items, err = self.run_launcher('--rerun-stages', 'D', '--adopt-source-change', '--source-change-reason', 'test', dry=True)
        self.assertIsNone(error)
        self.assertFalse(items['D'].get('reused_receipts'))
        self.assertFalse(items['E_features'].get('reused_receipts'))    # downstream of D: rebuilt, not adopted
        self.assertTrue(items['R'].get('reused_receipts'))

    def test_stale_stage_with_an_active_job_stops_the_launcher(self):
        self.write_receipts('current')
        (self.root / 'work/job_index.json').write_text(json.dumps({'D.0': dict(job_id='777', tasks=1, chunk=8, throttle=1, chained=False)}))
        self.set_job('777', 'RUNNING')
        error, items, err = self.run_launcher('--rerun-stages', 'D', dry=True)
        self.assertIn('never cancels', error)

    # ---- D: nothing is deleted ---------------------------------------------------------------------------
    def test_the_launcher_deletes_nothing(self):
        self.write_receipts('current')
        (self.root / 'data/derived').mkdir(parents=True)
        (self.root / 'data/derived/x.parquet').write_text('result')
        before = self.snapshot()
        self.edit(D_ONLY)
        error, _, _ = self.run_launcher('--rerun-stages', 'D')
        self.assertIsNone(error)
        after = self.snapshot()
        self.assertEqual(sorted(set(before) - set(after)), [])
        for name, size in before.items():
            if name.startswith('work/receipts') or name.startswith('data/'):
                self.assertEqual(after[name], size, name)   # old receipts stay until the new tasks replace them

    def test_dry_run_writes_nothing(self):
        self.write_receipts('current')
        before = self.snapshot()
        self.edit('pipeline/task.py')
        error, _, _ = self.run_launcher('--rerun-stages', 'D', dry=True)
        self.assertIsNone(error)
        self.assertEqual(self.snapshot(), before)


if __name__ == '__main__':
    unittest.main()
