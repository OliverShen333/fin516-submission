"""short dependency lists.

* the reduction is a transitive reduction: the shorter list implies every original dependency
  (reachability proof on the real stages graph) and never adds one;
* the longest list on the real graph drops;
* lists longer than --max-dependencies are collected by join jobs (afterok), so no sbatch
  receives more entries than the limit;
* the scheduler's dependency text is parsed for jobs of an earlier launch.
"""
import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

PACKAGE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PACKAGE / 'pipeline'))
sys.path.insert(0, str(PACKAGE / 'tests/launcher_concurrency'))
import integrated_runner as ir  # noqa: E402
import test_launcher_concurrency as fx2  # noqa: E402


def closure_of(plan):
    """plan: node -> list of nodes it waits for (the reduced lists). Returns node -> all nodes it transitively waits for."""
    memo = {}

    def walk(node):
        if node not in memo:
            memo[node] = set()
            for d in plan.get(node, []):
                memo[node] |= {d} | walk(d)
        return memo[node]
    return {n: walk(n) for n in plan}


class RealGraphTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.originals = []
        real = ir.reduce_dependencies

        def spy(jobs, closure):
            cls.originals.append(list(jobs))
            return real(jobs, closure)
        with tempfile.TemporaryDirectory() as tmp:
            argv = ['integrated_runner.py', '--run-root', str(Path(tmp) / 'run'), '--raw-root', tmp, '--max-array-tasks', '32',
                    '--max-running', '8', '--group-mode', 'parallel', '--dry-run']
            out, err = io.StringIO(), io.StringIO()
            with mock.patch.object(sys, 'argv', argv), mock.patch.object(ir, 'reduce_dependencies', spy),\
                    contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                ir.main()
        cls.items = [json.loads(line) for line in out.getvalue().splitlines() if line.startswith('{')]

    def test_every_planned_node_was_reduced_once(self):
        self.assertGreater(len(self.items), 200)
        self.assertEqual(len(self.items), len(self.originals))

    def test_reduced_list_implies_every_original_dependency(self):
        plan = {item['node']: item['dependencies'] for item in self.items}
        reach = closure_of(plan)
        checked = 0
        for item, original in zip(self.items, self.originals):
            self.assertTrue(set(item['dependencies']) <= set(original), item['node'] + ': the reduction added a dependency')
            for dependency in original:
                self.assertTrue(dependency in item['dependencies'] or dependency in {x for d in item['dependencies'] for x in reach[d]},
                                f"{item['node']}: {dependency} is not implied")
                checked += 1
        self.assertGreater(checked, 2000)

    def test_longest_list_drops(self):
        before = max(len(o) for o in self.originals)
        after = max(len(i['dependencies']) for i in self.items)
        self.assertGreater(before, 100)
        self.assertLessEqual(after, 10)
        self.assertLess(after, before)
        self.assertTrue(all(i['unreduced_dependencies'] == len(o) for i, o in zip(self.items, self.originals)))

    def test_default_limit_is_not_exceeded_on_the_real_graph(self):
        self.assertLessEqual(max(len(i['dependencies']) for i in self.items), ir.DEFAULT_MAX_DEPENDENCIES)

    def test_stage_order_rule_kept(self):
        """A stage that depends on another waits, directly or through its nodes, for every node of it."""
        plan = {item['node']: item['dependencies'] for item in self.items}
        reach = closure_of(plan)
        stages = json.loads((PACKAGE / 'pipeline/stages.json').read_text())['stages']
        by_stage = {}
        for node in plan:
            by_stage.setdefault(node.split('.')[0], []).append(node)
        for stage, spec in stages.items():
            first = f'{stage}.0'
            if first not in plan:
                continue
            for upstream in spec['depends']:
                for node in by_stage.get(upstream, []):
                    self.assertIn(node, reach[first], f'{first} must wait for {node}')


class ReductionUnitTests(unittest.TestCase):
    def test_transitive_reduction_keeps_only_the_nearest(self):
        closure = ir.DependencyClosure(ask=lambda job: set())
        closure.record('20', ['10'])
        closure.record('30', ['20', '10'])
        self.assertEqual(ir.reduce_dependencies(['10', '20', '30', '40'], closure), ['30', '40'])
        self.assertEqual(ir.reduce_dependencies(['10', '10', '20'], closure), ['20'])

    def test_unrelated_jobs_are_all_kept(self):
        closure = ir.DependencyClosure(ask=lambda job: set())
        self.assertEqual(ir.reduce_dependencies(['1', '2', '3'], closure), ['1', '2', '3'])

    def test_scheduler_dependencies_of_an_earlier_launch_are_used(self):
        asked = []

        def ask(job):
            asked.append(job)
            return {'20': {'10'}}.get(job, set())
        closure = ir.DependencyClosure(ask=ask)
        self.assertEqual(ir.reduce_dependencies(['10', '20'], closure), ['20'])

    def test_squeue_dependency_text_is_parsed(self):
        def run(stdout, code=0):
            return mock.Mock(returncode=code, stdout=stdout, stderr='')
        for text, expected in [('afterok:3533106(unfulfilled)\n', {'3533106'}),
                               ('afterok:3532999_*(failed),afterok:3533013(unfulfilled)\n', {'3532999', '3533013'}),
                               ('(null)\n', set()), ('', set())]:
            with mock.patch.object(ir.subprocess, 'run', return_value=run(text)):
                self.assertEqual(ir.scheduler_dependencies('1'), expected, text)
        with mock.patch.object(ir.subprocess, 'run', return_value=run('', 1)):
            self.assertEqual(ir.scheduler_dependencies('1'), set())

    def test_join_chunks_respect_the_limit(self):
        made = []

        def submit(chunk):
            made.append(list(chunk))
            return 'J%d' % len(made)
        jobs = [str(k) for k in range(95)]
        final = ir.join_dependencies(jobs, 40, submit)
        self.assertLessEqual(len(final), 40)
        self.assertTrue(all(len(c) <= 40 for c in made))
        self.assertEqual(sorted(sum((c for c in made if not c[0].startswith('J')), []), key=int), jobs)
        self.assertEqual(ir.join_dependencies(jobs[:40], 40, submit), jobs[:40])


class JoinLauncherTests(fx2.Base):
    def test_long_list_goes_through_join_jobs(self):
        many = {'D': fx2.independent(9)}
        error, items = self.launch(many, ['--max-array-tasks', '1', '--max-dependencies', '3'], only='D,E_features')
        self.assertIsNone(error)
        sent = json.loads(self.state_file.read_text())['submitted']
        self.assertTrue(all(len(s['deps']) <= 3 for s in sent), [len(s['deps']) for s in sent])
        joins = [s for s in sent if s['name'].startswith('fin516-join-')]
        self.assertTrue(joins)
        features = [s for s in sent if s['name'] == 'fin516-E_features.0'][0]
        d_jobs = {s['job'] for s in sent if s['name'].startswith('fin516-D.')}
        self.assertEqual(len(d_jobs), 9)
        by_job = {s['job']: s for s in sent}

        def waits(job):
            result = set()
            for d in by_job[job]['deps'] if job in by_job else []:
                result |= {d} | waits(d)
            return result
        self.assertTrue(d_jobs <= waits(features['job']), 'E_features.0 no longer waits for every D node')


if __name__ == '__main__':
    unittest.main()
