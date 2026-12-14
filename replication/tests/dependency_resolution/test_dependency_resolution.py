"""One resolution of every dependency node against the fake sbatch/squeue/sacct shim.

Each case runs the real launcher main(). The cluster is simulated around the shim: while the launcher
waits for the QOS submit budget, jobs finish, Slurm purges them (MinJobAge) and task receipts appear.
"""
import contextlib
import io
import json
import random
import sys
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fake_cluster as fc  # noqa: E402
from fake_cluster import Base, ir, OLD_HASH  # noqa: E402

COMMANDS = [['code/placeholder.py']]


def make_records(counts, depends=None):
    """records(): stage -> list of tasks; counts: stage -> number of tasks (default 1)."""
    depends = depends or {}

    def records(stage, months, smoke):
        n = counts.get(stage, 1)
        return [dict(id=str(i), commands=COMMANDS, payload=dict(stage=stage, n=i), depends=depends.get(stage, {}).get(str(i), []))
                for i in range(n)]
    return records


class Scenario(Base):
    def setUp(self):
        super().setUp()
        self.root = Path(self.tmp) / 'run'
        self.sleeps = []
        self.events = {}   # sleep number (1 based) -> callback

    # ---- cluster actions -------------------------------------------------------------------------
    def job_of(self, node):
        self.shim.load()
        return next(s['job'] for s in self.shim.state['submitted'] if s['name'] == 'fin516-' + node)

    def finish(self, node, receipts=True, purge=True, numerical=None, state='COMPLETED', job=None):
        job = job or self.job_of(node)
        self.shim.set_job(job, state, not purge, True)
        if receipts:
            fc.write_receipts(self.root, node, job, numerical)

    def set_state(self, node, state):
        self.shim.set_job(self.job_of(node), state, True, True)

    def old_state(self, stages, counts=None):
        """A run that already holds receipts (old numerical hash) and a job index for these stages."""
        counts = counts or {}
        (self.root / 'work').mkdir(parents=True)
        index = {}
        for number, stage in enumerate(stages):
            n = counts.get(stage, 1)
            tasks = [dict(id=str(i), stage=stage, commands=COMMANDS, payload=dict(stage=stage, n=i)) for i in range(n)]
            fc.write_old_receipts(self.root, stage + '.0', tasks, 900 + number)
            index[stage + '.0'] = dict(job_id=str(900 + number), tasks=n, chunk=8, throttle=2, chained=False)
        (self.root / 'work/job_index.json').write_text(json.dumps(index))

    # ---- launcher --------------------------------------------------------------------------------
    def launch(self, only, counts=None, extra=(), throttle=None, resume=False, depends=None):
        self.shim.load()
        self.shim.state['throttle'] = dict(throttle or {})
        self.shim.save()

        def sleep(seconds):
            self.sleeps.append(seconds)
            if len(self.sleeps) in self.events:
                self.events[len(self.sleeps)]()

        argv = ['integrated_runner.py', '--run-root', str(self.root), '--raw-root', self.tmp, '--only', only,
                *(['--resume'] if resume else []), *extra]
        out = io.StringIO()
        with mock.patch.dict(ir.os.environ, self.shim.env()), mock.patch.object(sys, 'argv', argv),\
                mock.patch.object(ir, 'records', make_records(counts or {}, depends)), mock.patch.object(ir.time, 'sleep', sleep),\
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            try:
                ir.main()
                error = None
            except RuntimeError as exc:
                error = str(exc)
        self.shim.load()
        return error, [(s['name'], s['deps']) for s in self.shim.state['submitted']]


class PruneAfterComparison(Scenario):
    def run_case(self, finding, prune=True):
        def finish_comparison():
            self.finish('comparison.0', receipts=finding, state='COMPLETED' if finding else 'FAILED')
            if finding:
                path = self.root/'work/receipts/comparison.0.0.json'
                receipt = json.loads(path.read_text())
                receipt['comparison'] = dict(status='FAIL', cells=1, failed=1)
                path.write_text(json.dumps(receipt))

        self.old_state(['PDF'])
        self.events[1] = finish_comparison
        return self.launch('comparison', resume=True, extra=['--prune'] if prune else [],
                           throttle={'fin516-prune.0': 2})

    def test_completed_comparison_finding_unblocks_requested_prune(self):
        error, submitted = self.run_case(finding=True)
        self.assertIsNone(error)
        self.assertEqual(submitted, [('fin516-comparison.0', []), ('fin516-prune.0', [])])

    def test_failed_comparison_does_not_unblock_prune(self):
        error, submitted = self.run_case(finding=False)
        self.assertRegex(error, r'comparison.*ended in FAILED')
        self.assertEqual(submitted, [('fin516-comparison.0', [])])

    def test_default_does_not_submit_prune(self):
        error, submitted = self.run_case(finding=True, prune=False)
        self.assertIsNone(error)
        self.assertEqual(submitted, [('fin516-comparison.0', [])])


class WaitingConsumer(Scenario):
    """R is submitted, funding waits for the QOS submit budget (two refusals), then R's job ends."""

    def run_case(self, outcome, counts=None, **kwargs):
        def end_of_r():
            if outcome == 'ok':
                self.finish('R.0')
            elif outcome == 'no_receipts':
                self.finish('R.0', receipts=False)
            elif outcome == 'failed':
                self.finish('R.0', receipts=False, state='FAILED')
            elif outcome == 'unknown':
                self.shim.set_job(self.job_of('R.0'), 'COMPLETED', False, False)
            elif outcome == 'old_hash':
                self.finish('R.0', numerical=OLD_HASH)
            elif outcome == 'other_job':
                self.shim.set_job(self.job_of('R.0'), 'COMPLETED', False, True)
                fc.write_receipts(self.root, 'R.0', '4242')
            elif outcome == 'timeout_with_receipts':
                self.finish('R.0', state='TIMEOUT')
        if outcome != 'live':
            self.events[1] = end_of_r
        return self.launch('R,funding', counts=counts, throttle={'fin516-funding.0': 2}, **kwargs)

    def test_failure1_purged_completed_with_receipts_drops_afterok(self):
        error, submitted = self.run_case('ok')
        self.assertIsNone(error)
        self.assertEqual(self.sleeps[:2], [30, 30])
        self.assertEqual(submitted, [('fin516-R.0', []), ('fin516-funding.0', [])])

    def test_array_node_receipts_carry_their_own_task_job_ids(self):
        error, submitted = self.run_case('ok', counts={'R': 3})
        self.assertIsNone(error)
        self.assertEqual(submitted[1], ('fin516-funding.0', []))
        ids = {json.loads(p.read_text())['job_id'] for p in (self.root / 'work/receipts').glob('R.0.*.json')}
        self.assertEqual(len(ids), 3, 'array tasks have distinct SLURM_JOB_IDs; only array_job_id equals the submitted job')

    def test_live_pending_job_keeps_afterok(self):
        error, submitted = self.run_case('live')
        self.assertIsNone(error)
        self.assertEqual(submitted[1][1], [self.job_of('R.0')])

    def test_failed_job_stops_naming_node_job_and_state(self):
        error, submitted = self.run_case('failed')
        self.assertRegex(error, r'job %s \(stage R\) of funding\.0 ended in FAILED \(node R\.0\)' % self.job_of('R.0'))
        self.assertEqual(len(submitted), 1)

    def test_unknown_job_stops(self):
        error, submitted = self.run_case('unknown')
        self.assertRegex(error, r'job %s \(stage R\) of funding\.0 is unknown to squeue and sacct' % self.job_of('R.0'))
        self.assertEqual(len(submitted), 1)

    def test_completed_job_without_receipts_stops(self):
        error, submitted = self.run_case('no_receipts')
        self.assertRegex(error, r'receipts are missing for R\.0')
        self.assertRegex(error, r'COMPLETED')
        self.assertEqual(len(submitted), 1)

    def test_receipt_with_an_old_numerical_hash_stops(self):
        error, submitted = self.run_case('old_hash')
        self.assertRegex(error, r'receipts are missing for R\.0 .*numerical hash ffffffffffff')
        self.assertEqual(len(submitted), 1)

    def test_receipt_written_by_another_job_stops(self):
        error, submitted = self.run_case('other_job')
        self.assertRegex(error, r'receipts are missing for R\.0 .*written by job 4242')
        self.assertEqual(len(submitted), 1)

    def test_receipts_win_over_a_failed_accounting_state(self):
        """(b) before (c): every valid receipt exists, so the dependency is satisfied."""
        error, submitted = self.run_case('timeout_with_receipts')
        self.assertIsNone(error)
        self.assertEqual(submitted[1], ('fin516-funding.0', []))

    def test_dependencies_are_resolved_again_on_every_pass(self):
        """Pass 1 sees R running (kept); a later pass sees it finished and purged (dropped)."""
        self.events[1] = lambda: self.set_state('R.0', 'RUNNING')
        self.events[2] = lambda: self.finish('R.0')
        error, submitted = self.launch('R,funding', throttle={'fin516-funding.0': 3})
        self.assertIsNone(error)
        self.assertEqual(submitted, [('fin516-R.0', []), ('fin516-funding.0', [])])


class SplitStage(Scenario):
    """Failure 5: stage H4 is split into three nodes (the third reduces the first two); C waits."""

    COUNTS = {'H4': 3}
    DEPENDS = {'H4': {'2': ['0', '1']}}

    def run_case(self, finished, receipts=True, extra=()):
        def event():
            for node in ('H4.0', 'H4.1'):
                if node in finished:
                    self.finish(node, receipts=receipts if node in finished else False)
            self.set_state('H4.2', 'RUNNING')
        self.events[1] = event
        return self.launch('H4,C', counts=self.COUNTS, depends=self.DEPENDS, extra=['--max-array-tasks', '1', *extra],
                           throttle={'fin516-C.0': 2})

    def test_failure5_earlier_nodes_purged_reduction_node_running(self):
        error, submitted = self.run_case(['H4.0', 'H4.1'])
        self.assertIsNone(error)
        self.assertEqual(submitted[-1], ('fin516-C.0', [self.job_of('H4.2')]))

    def test_dropped_node_without_receipts_stops_and_names_the_node(self):
        error, submitted = self.run_case(['H4.0', 'H4.1'], receipts=False)
        self.assertRegex(error, r'receipts are missing for H4\.[01]')
        self.assertNotIn('fin516-C.0', [s[0] for s in submitted])

    def test_receipts_are_checked_for_the_dropped_node_only(self):
        """H4.2 is running and has no receipt; that must not matter for the purged H4.0 and H4.1."""
        error, submitted = self.run_case(['H4.0', 'H4.1'])
        self.assertIsNone(error)
        self.assertFalse(list((self.root / 'work/receipts').glob('H4.2.*.json')))


class SplitStageOutsideThePlan(Scenario):
    """Failure 5 shape from a recorded run: H4.0 to H4.2 were submitted by an earlier launch (job_index.json), the
    launch plans only C, H4.0 and H4.1 are purged while C waits, the reduction node H4.2 still runs."""

    def run_case(self, receipts):
        (self.root / 'work').mkdir(parents=True)
        jobs = {'H4.0': '201', 'H4.1': '202', 'H4.2': '203'}
        (self.root / 'work/job_index.json').write_text(json.dumps(
            {n: dict(job_id=j, tasks=1, chunk=8, throttle=1, chained=False) for n, j in jobs.items()}))
        for node, job in jobs.items():
            self.shim.set_job(job, 'RUNNING', True, True)
        self.shim.load()
        self.shim.state['next'] = 300
        self.shim.save()
        for node in receipts:
            task = dict(id='0', stage='H4', commands=COMMANDS, payload=dict(stage='H4', n=int(node[-1])))
            fc.write_old_receipts(self.root, node, [task], jobs[node], numerical=fc.current_hash('H4'))

        def purge():
            for node in ('H4.0', 'H4.1'):
                self.shim.set_job(jobs[node], 'COMPLETED', False, True)
        self.events[1] = purge
        return self.launch('C', resume=True, throttle={'fin516-C.0': 2})

    def test_failure5_recorded_nodes_purged_reduction_node_running(self):
        error, submitted = self.run_case(['H4.0', 'H4.1'])
        self.assertIsNone(error)
        self.assertEqual(submitted, [('fin516-C.0', ['203'])])

    def test_dropped_recorded_node_without_receipts_stops(self):
        error, submitted = self.run_case(['H4.0'])
        self.assertRegex(error, r'receipts are missing for H4\.1')
        self.assertEqual(submitted, [])


class RerunStages(Scenario):
    """Failure 8: --rerun-stages R marks R and funding stale; their old receipts must not be reused,
    but a receipt written in this launch by the job the launcher submitted is valid."""

    def prepare(self):
        self.old_state(['R', 'funding'])

    def run_case(self, outcome):
        def end():
            if outcome == 'fresh':
                self.finish('R.0')
            elif outcome == 'none':
                self.finish('R.0', receipts=False)
        self.events[1] = end
        return self.launch('R,funding', resume=True, extra=['--rerun-stages', 'R'], throttle={'fin516-funding.0': 2})

    def test_failure8_rerun_stage_node_purged_with_fresh_receipt(self):
        self.prepare()
        error, submitted = self.run_case('fresh')
        self.assertIsNone(error)
        self.assertEqual(submitted, [('fin516-R.0', []), ('fin516-funding.0', [])])

    def test_rerun_stage_node_purged_without_fresh_receipt_stops(self):
        """Only the OLD receipt (old hash, old job) exists: it must never satisfy the dependency."""
        self.prepare()
        error, submitted = self.run_case('none')
        self.assertRegex(error, r'receipts are missing for R\.0')
        self.assertRegex(error, r'numerical hash ffffffffffff')
        self.assertEqual([s[0] for s in submitted], ['fin516-R.0'])

    def test_rerun_stage_node_still_running_keeps_afterok(self):
        self.prepare()
        error, submitted = self.run_case('live')
        self.assertIsNone(error)
        self.assertEqual(submitted[1][1], [self.job_of('R.0')])

    def test_old_receipts_of_a_rerun_stage_are_not_reused(self):
        self.prepare()
        error, submitted = self.run_case('fresh')
        self.assertIn('fin516-R.0', [s[0] for s in submitted])
        self.assertIn('fin516-funding.0', [s[0] for s in submitted])


class OutsideThePlan(Scenario):
    """A producer stage that is not in this launch is a node reused from an earlier launch: the resume rules decide."""

    def test_reused_node_with_receipts_of_an_earlier_launch_is_satisfied(self):
        self.old_state(['R'])
        self.shim.set_job(900, 'RUNNING', True, True)
        self.events[1] = lambda: self.shim.set_job(900, 'COMPLETED', False, True)
        error, submitted = self.launch('funding', resume=True, throttle={'fin516-funding.0': 2},
                                       extra=['--adopt-source-change', '--source-change-reason', 'test'])
        self.assertIsNone(error)
        self.assertEqual(submitted, [('fin516-funding.0', [])])

    def test_reused_node_without_receipts_stops(self):
        self.old_state(['R'])
        for path in (self.root / 'work/receipts').glob('R.*'):
            path.unlink()
        self.shim.set_job(900, 'RUNNING', True, True)
        self.events[1] = lambda: self.shim.set_job(900, 'COMPLETED', False, True)
        error, submitted = self.launch('funding', resume=True, throttle={'fin516-funding.0': 2})
        self.assertRegex(error, r'receipts are missing for R\.0')
        self.assertEqual(submitted, [])


class ResolveDependencyUnit(Base):
    """The decision order of ir.resolve_dependency with the scheduler states of the shim."""

    def decide(self, ctld, state, acct, problem):
        self.shim.set_job(7, state, ctld, acct)
        calls = []
        with mock.patch.dict(ir.os.environ, self.shim.env()):
            try:
                result = ir.resolve_dependency('c.0', 'R', 'R.0', '7', lambda node, job: calls.append((node, job)) or problem)
            except RuntimeError as exc:
                result = str(exc)
        return result, calls

    def test_live_states_keep_afterok_without_reading_receipts(self):
        for state in ['PENDING', 'RUNNING', 'SUSPENDED', 'COMPLETING', 'CONFIGURING']:
            self.assertEqual(self.decide(True, state, True, None), ('live', []), state)

    def test_valid_receipts_satisfy_a_purged_job(self):
        self.assertEqual(self.decide(False, 'COMPLETED', True, None), ('satisfied', [('R.0', '7')]))

    def test_valid_receipts_satisfy_even_when_the_scheduler_knows_nothing(self):
        self.assertEqual(self.decide(False, 'COMPLETED', False, None), ('satisfied', [('R.0', '7')]))

    def test_failure_states_stop_when_receipts_are_not_valid(self):
        for state in ['FAILED', 'CANCELLED', 'TIMEOUT', 'OUT_OF_MEMORY', 'NODE_FAIL']:
            result, _ = self.decide(False, state, True, 'missing')
            self.assertRegex(result, rf'job 7 \(stage R\) of c\.0 ended in {state} \(node R\.0\)')

    def test_unknown_job_without_receipts_stops(self):
        result, _ = self.decide(False, 'COMPLETED', False, 'missing')
        self.assertRegex(result, 'unknown to squeue and sacct')

    def test_completed_job_without_receipts_stops(self):
        result, _ = self.decide(False, 'COMPLETED', True, 'no receipt for task 0')
        self.assertRegex(result, r'receipts are missing for R\.0 \(no receipt for task 0; job 7, state COMPLETED')

    def test_failed_array_task_while_others_run_is_reported(self):
        self.shim.set_job(7, 'RUNNING', True, True)
        (self.shim.dir / 'sacct').write_text(f'#!{sys.executable}\nprint("RUNNING")\nprint("FAILED")\n')
        with mock.patch.dict(ir.os.environ, self.shim.env()), self.assertRaisesRegex(RuntimeError, 'ended in FAILED'):
            ir.resolve_dependency('c.0', 'R', 'R.0', '7', lambda node, job: None)

    def test_satisfied_nodes_are_not_asked_again(self):
        seen = set()
        self.shim.set_job(7, 'COMPLETED', False, True)
        with mock.patch.dict(ir.os.environ, self.shim.env()):
            first = ir.resolve_dependencies('c.0', [('R', 'R.0', '7')], lambda n, j: None, seen)
            (self.shim.dir / 'squeue').write_text('#!/bin/false\n')
            second = ir.resolve_dependencies('c.0', [('R', 'R.0', '7')], lambda n, j: self.fail('asked again'), seen)
        self.assertEqual((first, second, seen), ([], [], {('R.0', '7')}))


class RandomisedSubmission(Scenario):
    """Random throttle waits, job progress and purges at random moments never abort a launch in which every job
    completes with its receipts (the cluster advances before every scheduler call, also between the check and sbatch)."""

    STAGES = 'R,D,DA,funding,E_features'
    PRODUCERS = {'D': ['R'], 'DA': ['R'], 'funding': ['R'], 'E_features': ['D']}

    def simulate(self, seed, rerun):
        rng = random.Random(seed)
        counts = {'R': rng.randint(1, 3), 'D': rng.randint(1, 5), 'DA': rng.randint(1, 3), 'funding': 1, 'E_features': rng.randint(1, 4)}
        extra = []
        if rerun:
            self.old_state(self.STAGES.split(','), counts)   # recorded chunk size 8: one node per stage
            extra += ['--rerun-stages', 'R']
        else:
            extra += ['--max-array-tasks', str(rng.randint(1, 2))]
        self.shim.load()
        throttle = {f'fin516-{s}.{i}': rng.randint(0, 4) for s in self.STAGES.split(',') for i in range(6)}
        run = ir.subprocess.run
        log = []

        def tick():
            self.shim.load()
            jobs = self.shim.state['jobs']
            for entry in self.shim.state['submitted']:
                job, name = entry['job'], entry['name']
                v = jobs[job]
                if v['state'] == 'PENDING' and all(jobs.get(d, {}).get('state') == 'COMPLETED' for d in entry['deps']) and rng.random() < .5:
                    v['state'] = 'RUNNING'
                elif v['state'] == 'RUNNING' and rng.random() < .4:
                    v['state'] = 'COMPLETED'
                    fc.write_receipts(self.root, name[len('fin516-'):], job)
                elif v['state'] == 'COMPLETED' and v['ctld'] and rng.random() < .5:
                    v['ctld'] = False
            self.shim.save()

        def wrapped(cmd, *args, **kwargs):
            if cmd[0] in ('squeue', 'sacct', 'sbatch'):
                tick()
            if cmd[0] == 'sbatch':
                # Before the submission: every producer node that is not a listed dependency must be COMPLETED.
                name = [c.split('=', 1)[1] for c in cmd if c.startswith('--job-name=')][0][len('fin516-'):]
                deps = [c.split('afterok:')[1].split(':') for c in cmd if c.startswith('--dependency=')]
                deps = set(deps[0]) if deps else set()
                self.shim.load()
                state = self.shim.state
                stage = name.split('.')[0]
                for entry in state['submitted']:
                    producer = entry['name'][len('fin516-'):]
                    if producer.split('.')[0] in self.PRODUCERS.get(stage, []) and entry['job'] not in deps:
                        log.append((name, producer, state['jobs'][entry['job']]['state']))
            return run(cmd, *args, **kwargs)

        self.events = {}
        with mock.patch.object(ir.subprocess, 'run', wrapped):
            error, submitted = self.launch(self.STAGES, counts=counts, extra=extra, throttle=throttle, resume=rerun)
        return error, submitted, log

    def check(self, seed, rerun):
        error, submitted, dropped = self.simulate(seed, rerun)
        self.assertIsNone(error, f'seed {seed} rerun {rerun}')
        names = [n for n, _ in submitted]
        self.assertEqual(len(names), len(set(names)), 'each node is submitted exactly once')
        for consumer, producer, state in dropped:
            self.assertEqual(state, 'COMPLETED', f'seed {seed}: {consumer} dropped afterok on {producer} while it was {state}')
        return len(names)

    def test_random_sequences_fresh_launch(self):
        for seed in range(12):
            self.setUp()
            self.check(seed, False)

    def test_random_sequences_rerun_stages(self):
        for seed in range(100, 112):
            self.setUp()
            self.check(seed, True)


if __name__ == '__main__':
    unittest.main()
