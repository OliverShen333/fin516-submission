"""A purged COMPLETED dependency job is verified by its own node only.

Split stage H4 has nodes H4.0, H4.1 and H4.2; the next stage C waits for the QOS submit
budget. While it waits Slurm purges (MinJobAge) some H4 jobs. The launcher must keep afterok
for the jobs still live and verify receipts only of the nodes it drops.
"""
import contextlib
import hashlib
import io
import json
import sys
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'launcher_dependencies'))
import test_launcher_dependencies as base  # noqa: E402
Base, ir, PACKAGE, LaunchTests = base.Base, base.ir, base.PACKAGE, base.LaunchTests
del base

JOBS = {'H4.0': '201', 'H4.1': '202', 'H4.2': '203'}


class PartialPurge(Base):
    COMMANDS = [['code/placeholder.py']]

    def receipt(self, root, node, payload, **override):
        directory = root / 'work/receipts'
        directory.mkdir(parents=True, exist_ok=True)
        task = dict(commands=self.COMMANDS, payload=payload)
        body = dict(task=task,
                    protocol_sha256=hashlib.sha256((PACKAGE / 'pipeline/protocol.json').read_bytes()).hexdigest(),
                    lock_sha256=hashlib.sha256((PACKAGE / 'requirements.lock').read_bytes()).hexdigest(),
                    source_sha256=LaunchTests.source_map(), outputs={})
        body.update(override)
        (directory / f'{node}.{node[-1]}.json').write_text(json.dumps(body))

    def launch(self, purged, receipts, extra=(), states=None, only='H4,C'):
        """purged: nodes purged while C waits; receipts: node -> 'ok' | 'missing' | 'mismatch'."""
        root = Path(self.tmp) / 'run'
        (root / 'work').mkdir(parents=True)
        index = {n: dict(job_id=j, tasks=1, chunk=1, throttle=8, chained=False) for n, j in JOBS.items()}
        (root / 'work/job_index.json').write_text(json.dumps(index))
        for node, job in JOBS.items():
            self.shim.set_job(job, (states or {}).get(node, 'RUNNING'), True, True)
        self.shim.load()
        self.shim.state['next'] = 300
        self.shim.state['throttle'] = {'fin516-C.0': 2}
        self.shim.save()
        sleeps = []

        def records(stage, months, smoke):
            if stage == 'H4':
                return [dict(id='0', commands=self.COMMANDS, payload=dict(stage='H4', n=0)),
                        dict(id='1', commands=self.COMMANDS, payload=dict(stage='H4', n=1)),
                        dict(id='2', commands=self.COMMANDS, payload=dict(stage='H4', n=2), depends=['0', '1'])]
            return [dict(id='0', commands=self.COMMANDS, payload=dict(stage=stage))]

        def sleep(seconds):
            sleeps.append(seconds)
            if len(sleeps) != 1:
                return
            for node in purged:
                self.shim.set_job(JOBS[node], 'COMPLETED', False, True)
            for node, kind in receipts.items():
                if kind == 'ok':
                    self.receipt(root, node, dict(stage='H4', n=int(node[-1])))
                elif kind == 'mismatch':
                    self.receipt(root, node, dict(stage='H4', n=int(node[-1])), protocol_sha256='0' * 64)

        argv = ['integrated_runner.py', '--run-root', str(root), '--raw-root', self.tmp, '--only', only,
                '--resume', *extra]
        out = io.StringIO()
        with mock.patch.dict(ir.os.environ, self.shim.env()), mock.patch.object(sys, 'argv', argv),\
                mock.patch.object(ir, 'records', records), mock.patch.object(ir.time, 'sleep', sleep),\
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            try:
                ir.main()
                error = None
            except RuntimeError as exc:
                error = str(exc)
        self.shim.load()
        return error, self.shim.state['submitted'], sleeps

    def test_split_stage_partly_purged_keeps_the_live_job(self):
        error, submitted, sleeps = self.launch(['H4.0', 'H4.1'], {'H4.0': 'ok', 'H4.1': 'ok'})
        self.assertIsNone(error)
        self.assertEqual(sleeps[:2], [30, 30])
        self.assertEqual([(s['name'], s['deps']) for s in submitted], [('fin516-C.0', ['203'])])

    def test_dropped_node_without_receipt_stops_and_names_the_node(self):
        error, submitted, _ = self.launch(['H4.0', 'H4.1'], {'H4.0': 'ok'})
        self.assertRegex(error, r'receipts are missing for H4\.1')
        self.assertEqual(submitted, [])

    def test_dropped_node_with_mismatching_receipt_stops(self):
        error, submitted, _ = self.launch(['H4.0', 'H4.1'], {'H4.0': 'ok', 'H4.1': 'mismatch'})
        self.assertRegex(error, r'protocol or environment lock changed: H4\.1')
        self.assertEqual(submitted, [])

    def test_whole_stage_complete_drops_every_dependency(self):
        error, submitted, _ = self.launch(['H4.0', 'H4.1', 'H4.2'], {n: 'ok' for n in JOBS})
        self.assertIsNone(error)
        self.assertEqual([(s['name'], s['deps']) for s in submitted], [('fin516-C.0', [])])

    def test_chained_consumer_checks_only_dropped_nodes(self):
        error, submitted, _ = self.launch(['H4.0', 'H4.1'], {'H4.0': 'ok', 'H4.1': 'ok'}, extra=['--chain-stages', 'C'])
        self.assertIsNone(error)
        self.assertEqual([(s['name'], s['deps']) for s in submitted], [('fin516-C.0', ['203'])])

    def test_last_node_purged_first_is_checked_alone(self):
        error, submitted, _ = self.launch(['H4.2'], {'H4.2': 'ok'}, states={'H4.0': 'RUNNING', 'H4.1': 'RUNNING'})
        self.assertIsNone(error)
        self.assertEqual(sorted(submitted[0]['deps']), ['201', '202'])

    def test_stage_outside_the_plan_partly_purged(self):
        """--only C: H4 is not in the plan; its purged nodes are still verified one by one."""
        error, submitted, _ = self.launch(['H4.0', 'H4.1'], {'H4.0': 'ok', 'H4.1': 'ok'}, only='C')
        self.assertIsNone(error)
        self.assertEqual([(s['name'], s['deps']) for s in submitted], [('fin516-C.0', ['203'])])

    def test_stage_outside_the_plan_missing_receipt_stops(self):
        error, submitted, _ = self.launch(['H4.0', 'H4.1'], {'H4.0': 'ok'}, only='C')
        self.assertRegex(error, r'receipts are missing for H4\.1')
        self.assertEqual(submitted, [])

    def test_stage_outside_the_plan_mismatching_receipt_stops(self):
        error, submitted, _ = self.launch(['H4.0', 'H4.1'], {'H4.0': 'ok', 'H4.1': 'mismatch'}, only='C')
        self.assertRegex(error, r'protocol or environment lock changed: H4\.1')

    def test_stage_outside_the_plan_whole_stage_complete(self):
        error, submitted, _ = self.launch(['H4.0', 'H4.1', 'H4.2'], {n: 'ok' for n in JOBS}, only='C')
        self.assertIsNone(error)
        self.assertEqual([(s['name'], s['deps']) for s in submitted], [('fin516-C.0', [])])

    def test_receipts_are_asked_for_the_dropped_node_only(self):
        """The acceptance run shape: the dropped job is checked through its own node, not the stage (H4.2 has no receipt)."""
        checked = []
        self.shim.set_job(201, 'COMPLETED', False, True)
        with mock.patch.dict(ir.os.environ, self.shim.env()):
            kept = ir.resolve_dependencies('C.0', [('H4', 'H4.0', '201')], lambda node, job: checked.append((node, job)))
        self.assertEqual((kept, checked), ([], [('H4.0', '201')]))


if __name__ == '__main__':
    unittest.main()
