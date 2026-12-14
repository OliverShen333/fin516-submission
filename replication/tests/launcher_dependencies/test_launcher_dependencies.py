"""Launcher dependency handling against a fake sbatch/squeue/sacct shim.

Covers the acceptance run failure: a dependency job finishes and is purged by Slurm
(MinJobAge) while the launcher waits for the QOS submit budget.
"""
import contextlib
import hashlib
import io
import json
import os
import shutil
import stat
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

PACKAGE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(PACKAGE), str(PACKAGE / 'pipeline')]
import integrated_runner as ir  # noqa: E402

SHIM = {
    'squeue': '''
import json, os, sys
state = json.load(open(os.environ['FAKE_SLURM']))
a = sys.argv[1:]
live = {'PENDING', 'RUNNING', 'SUSPENDED', 'COMPLETING'}
if '-u' in a:
    with_state = any('%T' in x for x in a)
    print('\\n'.join(j + (' ' + v['state'] if with_state else '') for j, v in state['jobs'].items() if v['ctld'] and v['state'] in live))
elif '-j' in a:
    v = state['jobs'].get(a[a.index('-j') + 1])
    if v and v['ctld']:
        print(v['state'])
    else:
        sys.stderr.write('slurm_load_jobs error: Invalid job id specified\\n')
        sys.exit(1)
''',
    'sacct': '''
import json, os, sys
state = json.load(open(os.environ['FAKE_SLURM']))
a = sys.argv[1:]
v = state['jobs'].get(a[a.index('-j') + 1])
if v and v['acct']:
    print(v['state'])
''',
    'sbatch': '''
import json, os, sys
path = os.environ['FAKE_SLURM']
state = json.load(open(path))
a = sys.argv[1:]
name = [x.split('=', 1)[1] for x in a if x.startswith('--job-name=')][0]
deps = [x.split('=', 1)[1][len('afterok:'):].split(':') for x in a if x.startswith('--dependency=')]
deps = deps[0] if deps else []
if state['throttle'].get(name, 0) > 0:
    state['throttle'][name] -= 1
    json.dump(state, open(path, 'w'))
    sys.stderr.write('sbatch: error: QOSMaxSubmitJobPerUserLimit\\n')
    sys.exit(1)
for d in deps:
    v = state['jobs'].get(d)
    if not v or not v['ctld']:
        sys.stderr.write('sbatch: error: Batch job submission failed: Job dependency problem\\n')
        sys.exit(1)
state['next'] += 1
job = str(state['next'])
state['jobs'][job] = dict(state='PENDING', ctld=True, acct=True)
state['submitted'].append(dict(name=name, job=job, deps=deps))
json.dump(state, open(path, 'w'))
print(job)
''',
}


class Shim:
    def __init__(self, base):
        self.dir = Path(base) / 'bin'
        self.dir.mkdir()
        self.state_file = Path(base) / 'state.json'
        for name, body in SHIM.items():
            path = self.dir / name
            path.write_text(f'#!{sys.executable}\n{body}')
            path.chmod(path.stat().st_mode | stat.S_IEXEC)
        self.state = dict(jobs={}, throttle={}, submitted=[], next=100)
        self.save()

    def save(self):
        self.state_file.write_text(json.dumps(self.state))

    def load(self):
        self.state = json.loads(self.state_file.read_text())

    def set_job(self, job, state, ctld, acct):
        self.load()
        self.state['jobs'][str(job)] = dict(state=state, ctld=ctld, acct=acct)
        self.save()

    def env(self):
        return {'PATH': f'{self.dir}{os.pathsep}{os.environ["PATH"]}', 'FAKE_SLURM': str(self.state_file), 'USER': 'tester'}


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.shim = Shim(self.tmp)


class StatusTests(Base):
    """Scheduler states as seen by the single dependency decision (ir.resolve_dependency)."""

    def status(self, job='7', problem='no receipts'):
        with mock.patch.dict(os.environ, self.shim.env()):
            return ir.resolve_dependency('funding.0', 'R', 'R.0', job, lambda node, j: problem)

    def test_live_states_keep_dependency(self):
        for state in ['PENDING', 'RUNNING', 'SUSPENDED']:
            self.shim.set_job(7, state, True, True)
            self.assertEqual(self.status(), 'live', state)

    def test_completed_after_purge_with_receipts_is_satisfied(self):
        self.shim.set_job(7, 'COMPLETED', False, True)
        self.assertEqual(self.status(problem=None), 'satisfied')

    def test_failure_states_name_job_and_stage(self):
        for state in ['FAILED', 'CANCELLED', 'TIMEOUT', 'OUT_OF_MEMORY', 'NODE_FAIL']:
            self.shim.set_job(7, state, False, True)
            with self.assertRaisesRegex(RuntimeError, rf'job 7 \(stage R\).*{state}'):
                self.status()

    def test_failed_array_task_while_others_run_is_reported(self):
        self.shim.set_job(7, 'RUNNING', True, True)
        # accounting also lists a failed array task: simulate with a second sacct row
        (self.shim.dir / 'sacct').write_text(f'#!{sys.executable}\nprint("RUNNING")\nprint("FAILED")\n')
        with self.assertRaisesRegex(RuntimeError, 'FAILED'):
            self.status()

    def test_unknown_job_fails_loudly(self):
        with self.assertRaisesRegex(RuntimeError, 'unknown to squeue and sacct'):
            self.status('999')

    def test_resolve_dependencies_filters_by_scheduler_state(self):
        self.shim.set_job(1, 'RUNNING', True, True)
        self.shim.set_job(2, 'COMPLETED', False, True)
        checked = []
        with mock.patch.dict(os.environ, self.shim.env()):
            kept = ir.resolve_dependencies('x.0', [('A', 'A.0', '1'), ('B', 'B.0', '2')], lambda node, job: checked.append(node))
        self.assertEqual(kept, ['1'])
        self.assertEqual(checked, ['B.0'])

    def test_completed_without_receipts_is_an_error(self):
        self.shim.set_job(2, 'COMPLETED', False, True)
        with mock.patch.dict(os.environ, self.shim.env()):
            with self.assertRaisesRegex(RuntimeError, 'receipts are missing for B.0'):
                ir.resolve_dependencies('x.0', [('B', 'B.0', '2')], lambda node, job: 'receipts of the node are missing')


class LaunchTests(Base):
    """Run the real launcher main() against the shim with a two-stage graph (R then funding)."""

    COMMANDS = [['code/placeholder.py']]

    @staticmethod
    def source_map():
        # Older launchers hash every Python file; the fixed launcher excludes launcher-only files.
        if hasattr(ir, 'production_source'):
            return ir.production_source()
        return {str(p.relative_to(PACKAGE)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted(PACKAGE.rglob('*.py')) if '__pycache__' not in p.parts}

    def write_receipt(self, root, node, payload, job=None):
        """A receipt as the job submitted by this launch writes it (current numerical hash, its own job id)."""
        import source_scope
        receipts = root / 'work/receipts'
        receipts.mkdir(parents=True, exist_ok=True)
        (receipts / f'{node}.0.json').write_text(json.dumps(dict(
            task=dict(commands=self.COMMANDS, payload=payload), status='succeeded', job_id=job, array_job_id=job,
            numerical_source=dict(stage=node.split('.')[0], sha256=source_scope.numerical_source(node.split('.')[0])['sha256'], files={}),
            protocol_sha256=hashlib.sha256((PACKAGE / 'pipeline/protocol.json').read_bytes()).hexdigest(),
            lock_sha256=hashlib.sha256((PACKAGE / 'requirements.lock').read_bytes()).hexdigest(),
            source_sha256=self.source_map(), outputs={})))

    def run_launcher(self, outcome):
        root = Path(self.tmp) / 'run'
        sleeps = []

        def fake_records(stage, months, smoke):
            return [dict(id='0', commands=self.COMMANDS, payload=dict(stage=stage))]

        def fake_sleep(seconds):
            sleeps.append(seconds)
            if len(sleeps) != 1:
                return
            # While the launcher waits, the dependency job finishes and Slurm purges it.
            job = self.shim.state_for_name('fin516-R.0')
            if outcome == 'live':
                return
            if outcome == 'unknown':
                self.shim.set_job(job, 'COMPLETED', False, False)
                return
            state = 'FAILED' if outcome == 'failed' else 'COMPLETED'
            self.shim.set_job(job, state, False, True)
            if outcome == 'completed_with_receipts':
                self.write_receipt(root, 'R.0', dict(stage='R'), job)

        argv = ['integrated_runner.py', '--run-root', str(root), '--raw-root', self.tmp, '--only', 'R,funding']
        self.shim.load()
        self.shim.state['throttle'] = {'fin516-funding.0': 2}
        self.shim.save()
        out = io.StringIO()
        with mock.patch.dict(os.environ, self.shim.env()), mock.patch.object(sys, 'argv', argv),\
                mock.patch.object(ir, 'records', fake_records), mock.patch.object(ir.time, 'sleep', fake_sleep),\
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            try:
                ir.main()
                error = None
            except RuntimeError as exc:
                error = str(exc)
        self.shim.load()
        return error, self.shim.state['submitted'], sleeps

    def setUp(self):
        super().setUp()
        shim = self.shim
        shim.state_for_name = lambda name: next(s['job'] for s in (shim.load() or shim.state)['submitted'] if s['name'] == name)

    def test_regression_dependency_purged_during_throttle(self):
        error, submitted, sleeps = self.run_launcher('completed_with_receipts')
        self.assertIsNone(error)
        self.assertEqual(sleeps[:2], [30, 30], 'the throttled wait must have happened')
        self.assertEqual([s['name'] for s in submitted], ['fin516-R.0', 'fin516-funding.0'])
        self.assertEqual(submitted[1]['deps'], [], 'completed and purged dependency must be omitted')

    def test_still_live_dependency_is_kept(self):
        error, submitted, _ = self.run_launcher('live')
        self.assertIsNone(error)
        self.assertEqual(submitted[1]['deps'], [submitted[0]['job']])

    def test_completed_without_receipts_stops(self):
        error, submitted, _ = self.run_launcher('completed_without_receipts')
        self.assertRegex(error, r'stage R finished but its receipts are missing for R\.0')
        self.assertEqual([s['name'] for s in submitted], ['fin516-R.0'])

    def test_failed_dependency_stops_with_job_and_stage(self):
        error, submitted, _ = self.run_launcher('failed')
        self.assertRegex(error, r'job %s \(stage R\) of funding\.0 ended in FAILED' % submitted[0]['job'])
        self.assertEqual(len(submitted), 1)

    def test_unknown_dependency_stops(self):
        error, submitted, _ = self.run_launcher('unknown')
        self.assertRegex(error, r'unknown to squeue and sacct')
        self.assertEqual(len(submitted), 1)


class StagingFileTests(unittest.TestCase):
    def test_hidden_tmp_staging_files_are_not_products(self):
        self.assertTrue(ir.staging_file('data/derived/x/2020-02/.perp.parquet.7.e4071ff8.tmp'))
        self.assertFalse(ir.staging_file('data/derived/x/2020-02/perp.parquet'))
        self.assertFalse(ir.staging_file('data/derived/x/result.tmp'))
        self.assertFalse(ir.staging_file('data/derived/x/.hidden.csv'))


class ComparisonTaskTests(Base):
    def execute(self, crash=False, incomplete=False):
        from pipeline import task

        root = Path(self.tmp)/'run'
        work = root/'work'
        work.mkdir(parents=True)
        (work/'environment.json').write_text('{}')
        taskfile = work/'task.json'
        taskfile.write_text(json.dumps([dict(stage='comparison', node='comparison.0', id='0',
            smoke=False, prerequisites=[], internal='comparison', commands=[],
            parents=['work/comparison', 'work/pdf_comparison'])]))

        def script(name, lines):
            path = Path(self.tmp)/f'{name}.py'
            path.write_text('\n'.join(lines) + '\n')
            return [str(path)]

        directory = work/'comparison'
        cells = script('cells', [
            'import gzip',
            'from pathlib import Path',
            f'out = Path({str(directory)!r})',
            'out.mkdir(exist_ok=True)',
            *(['raise SystemExit(1)'] if crash else []),
            """(out/'comparison.json').write_text('{"summary": {"status": "FAIL", "cells": 1, "failed": 1}}')""",
            "(out/'report.txt').write_text('One cell differs')",
            "with gzip.open(out/'cells.csv.gz', 'wt') as stream:",
            "    stream.write('source,reference,new\\na,1,2\\n')",
            'raise SystemExit(1)',
        ])
        pdf = script('pdf', [
            'from pathlib import Path',
            f'out = Path({str(work/"pdf_comparison")!r})',
            'out.mkdir(exist_ok=True)',
            "(out/'comparison.json').write_text('{}')",
        ])
        precision = script('precision', [
            'from pathlib import Path',
            f'out = Path({str(directory)!r})',
            *([] if incomplete else ["""(out/'paper_precision.json').write_text('{"verdict": "FAIL"}')"""]),
            "(out/'paper_precision.txt').write_text('Paper-precision verdict: FAIL')",
        ])
        env = dict(FIN516_RUN_ROOT=str(root), FIN516_WORK_DIR=str(work), SLURM_JOB_ID='101',
                   SLURM_ARRAY_JOB_ID='101', SLURM_ARRAY_TASK_ID='0')
        with mock.patch.dict(os.environ, env), mock.patch.object(sys, 'argv', ['task.py', str(taskfile)]), \
                mock.patch.object(task, 'assets', return_value=[cells, pdf, precision]), \
                contextlib.redirect_stdout(io.StringIO()):
            if crash or incomplete:
                with self.assertRaisesRegex(RuntimeError, 'Comparison did not write'):
                    task.main()
            else:
                task.main()
        return work

    def test_exit_one_with_full_reports_writes_success_receipt(self):
        work = self.execute()
        receipt = json.loads((work/'receipts/comparison.0.0.json').read_text())
        self.assertEqual(receipt['status'], 'succeeded')
        self.assertEqual(receipt['comparison'], dict(status='FAIL', cells=1, failed=1))
        self.assertIn('work/comparison/cells.csv.gz', receipt['outputs'])
        self.assertFalse((work/'failures/comparison.0.0.json').exists())

    def test_exit_one_without_reports_writes_failure(self):
        work = self.execute(crash=True)
        self.assertFalse((work/'receipts/comparison.0.0.json').exists())
        failure = json.loads((work/'failures/comparison.0.0.json').read_text())
        self.assertEqual(failure['status'], 'failed')

    def test_incomplete_precision_report_writes_failure(self):
        work = self.execute(incomplete=True)
        self.assertFalse((work/'receipts/comparison.0.0.json').exists())
        self.assertIn('paper_precision.json', (work/'failures/comparison.0.0.json').read_text())


class SourceHashTests(unittest.TestCase):
    def make(self, base):
        for rel, text in {'pipeline/task.py': 'a=1\n', 'pipeline/integrated_runner.py': 'r=1\n',
                          'code/x.py': 'x=1\n', 'tests/pipeline_contract/t.py': 't=1\n'}.items():
            path = Path(base) / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
        return Path(base)

    def test_launcher_and_tests_do_not_change_production_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            pkg = self.make(tmp)
            before = ir.production_source(pkg)
            full_before = {str(p.relative_to(pkg)): hashlib.sha256(p.read_bytes()).hexdigest() for p in pkg.rglob('*.py')}
            (pkg / 'pipeline/integrated_runner.py').write_text('r=2\n')
            (pkg / 'tests/launcher_dependencies').mkdir()
            (pkg / 'tests/launcher_dependencies/new.py').write_text('n=1\n')
            self.assertEqual(ir.production_source(pkg), before)
            # A receipt written before the change (full map) still matches.
            self.assertEqual(ir.recorded_production_source(full_before), before)
            self.assertEqual(set(before), {'pipeline/task.py', 'code/x.py'})

    def test_numerical_code_and_task_runner_stay_hashed(self):
        with tempfile.TemporaryDirectory() as tmp:
            pkg = self.make(tmp)
            before = ir.production_source(pkg)
            for rel in ['code/x.py', 'pipeline/task.py']:
                original = (pkg / rel).read_text()
                (pkg / rel).write_text(original + '# edit\n')
                self.assertNotEqual(ir.production_source(pkg), before, rel)
                (pkg / rel).write_text(original)


if __name__ == '__main__':
    unittest.main()
