"""Partial arrays must retain old receipts without relaxing fresh task checks."""
import json
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'dependency_resolution'))
from test_dependency_resolution import Scenario, fc, ir


class PartialResume(Scenario):
    def run_partial(self, change=False, stale=False):
        counts = {'R': 3}
        self.old_state(['R'], counts)
        receipts = self.root / 'work/receipts'
        (receipts / 'R.0.1.json').unlink()

        def finish():
            job = self.job_of('R.0')
            self.shim.set_job(job, 'COMPLETED', False, True)
            fc.write_receipts(self.root, 'R.0', job, only=None if stale else [1])
            if change:
                path = receipts / 'R.0.0.json'
                path.write_text(json.dumps(dict(json.loads(path.read_text()), job_id='123')))

        self.events[1] = finish
        extra = ['--rerun-stages', 'R'] if stale else ['--adopt-source-change', '--source-change-reason', 'test']
        with patch.object(ir.subprocess, 'run', wraps=ir.subprocess.run) as run:
            error, _ = self.launch('R,funding', counts=counts, resume=True, extra=extra,
                                   throttle={'fin516-funding.0': 2})
        arrays = [arg.split('%')[0] for call in run.call_args_list for arg in call.args[0]
                  if str(arg).startswith('--array=')]
        self.assertEqual(arrays, ['--array=0-2' if stale else '--array=1'])
        return error

    def test_middle_index_only(self):
        self.assertIsNone(self.run_partial())
        index = json.loads((self.root / 'work/job_index.json').read_text())
        self.assertEqual(index['R.0']['tasks'], 3)

    def test_retained_receipt_changed(self):
        self.assertIn('retained receipt changed', self.run_partial(change=True))

    def test_explicit_rebuild_submits_all_indices(self):
        self.assertIsNone(self.run_partial(stale=True))
