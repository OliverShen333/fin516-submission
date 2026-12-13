"""The launcher never repoints research_layout links while a job of the run is live."""
import contextlib
import io
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'launcher_dependencies'))
import test_launcher_dependencies as base  # noqa: E402
import layout_links  # noqa: E402

ir, PACKAGE = base.ir, base.PACKAGE


class RelinkLiveJobs(base.Base):
    @classmethod
    def setUpClass(cls):
        cls.old_dir = Path(tempfile.mkdtemp())
        cls.old = cls.old_dir/'old_release/replication'
        shutil.copytree(PACKAGE, cls.old, ignore=shutil.ignore_patterns('__pycache__', '_work'))

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.old_dir, True)

    def make_run(self):
        root = Path(self.tmp)/'run'
        layout = root/'work/research_layout'
        layout.mkdir(parents=True)
        for original, copied in json.loads((PACKAGE/'source_map.json').read_text()).items():
            if original.startswith(('code/', 'legacy/')):
                link = layout/original.rstrip('/')
                if link.exists() or link.is_symlink() or (link.parent.exists() and link.parent.is_symlink()):
                    continue
                link.parent.mkdir(parents=True, exist_ok=True)
                link.symlink_to(self.old/copied.rstrip('/'))
        (root/'work/job_index.json').write_text(json.dumps(
            {'H4.2': dict(job_id='203', tasks=1, chunk=1, throttle=8, chained=False)}))
        return root, layout

    def resume(self, root, dry=False):
        argv = ['integrated_runner.py', '--run-root', str(root), '--raw-root', self.tmp, '--only', 'C', '--resume'] + (['--dry-run'] if dry else [])
        err = io.StringIO()
        with mock.patch.dict(ir.os.environ, self.shim.env()), mock.patch.object(sys, 'argv', argv),\
                mock.patch.object(ir, 'records', lambda s, m, k: [dict(id='0', commands=[['code/placeholder.py']], payload=dict(stage=s))]),\
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
            try:
                ir.main()
                return None, err.getvalue()
            except RuntimeError as exc:
                return str(exc), err.getvalue()

    def targets(self, layout):
        return layout_links._links(layout)

    def test_blocked_while_old_release_job_runs(self):
        root, layout = self.make_run()
        self.shim.set_job(203, 'RUNNING', True, True)
        before = self.targets(layout)
        error, _ = self.resume(root)
        self.assertRegex(error, r'Refusing to refresh the research_layout links while jobs of this run are live: H4\.2 \(job 203, RUNNING\)')
        self.assertIn('scancel 203', error)
        self.assertEqual(self.targets(layout), before, 'no link may change')
        self.assertEqual(list((root/'work').glob('layout_relink_*.json')), [])
        self.shim.load()
        self.assertEqual(self.shim.state['submitted'], [])

    def test_pending_job_also_blocks(self):
        root, layout = self.make_run()
        self.shim.set_job(203, 'PENDING', True, True)
        error, _ = self.resume(root)
        self.assertRegex(error, r'job 203, PENDING')

    def test_dry_run_warns_but_plans(self):
        root, layout = self.make_run()
        self.shim.set_job(203, 'RUNNING', True, True)
        before = self.targets(layout)
        error, log = self.resume(root, dry=True)
        self.assertIsNone(error)
        self.assertIn('a real resume would refuse the refresh', log)
        self.assertEqual(self.targets(layout), before)

    def test_relinks_when_no_job_is_live(self):
        root, layout = self.make_run()
        self.shim.set_job(203, 'COMPLETED', False, True)
        error, log = self.resume(root)
        self.assertNotIn('Refusing to refresh', error or '')
        self.assertIn('layout-links: refreshed', log)
        self.assertEqual(layout_links.plan(root, PACKAGE)['changes'], [])

    def test_job_of_another_run_does_not_block(self):
        root, layout = self.make_run()
        self.shim.set_job(203, 'COMPLETED', False, True)
        self.shim.set_job(999, 'RUNNING', True, True)  # not in this run's job_index
        with mock.patch.dict(ir.os.environ, self.shim.env()):
            self.assertEqual(ir.relink_blockers(json.loads((root/'work/job_index.json').read_text())), [])


if __name__ == '__main__':
    unittest.main()
