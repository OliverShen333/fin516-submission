"""Launcher concurrency: per-stage chunking, parallel groups and the concurrency caps.

Runs the real launcher main() against a fake sbatch/squeue/sacct shim.
"""
import contextlib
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
sys.path.insert(0, str(PACKAGE / 'pipeline'))
import integrated_runner as ir  # noqa: E402

SQUEUE = '''
import json, os, sys
state = json.load(open(os.environ['FAKE_SLURM']))
a = sys.argv[1:]
live = {'PENDING', 'RUNNING'}
if '-u' in a:
    print('\\n'.join(j for j, v in state['jobs'].items() if v['state'] in live))
elif '-j' in a:
    v = state['jobs'].get(a[a.index('-j') + 1])
    if v and v['state'] in live:
        print(v['state'])
    else:
        sys.stderr.write('slurm_load_jobs error: Invalid job id specified\\n')
        sys.exit(1)
'''
SACCT = '''
import json, os, sys
state = json.load(open(os.environ['FAKE_SLURM']))
a = sys.argv[1:]
v = state['jobs'].get(a[a.index('-j') + 1])
if v:
    print(v['state'])
'''
SBATCH = '''
import json, os, sys
path = os.environ['FAKE_SLURM']
state = json.load(open(path))
a = sys.argv[1:]
name = [x.split('=', 1)[1] for x in a if x.startswith('--job-name=')][0]
deps = [x.split('=', 1)[1][len('afterok:'):].split(':') for x in a if x.startswith('--dependency=')]
deps = deps[0] if deps else []
array = [x.split('=', 1)[1] for x in a if x.startswith('--array=')]
state['next'] += 1
job = str(state['next'])
state['jobs'][job] = dict(state='PENDING')
state['submitted'].append(dict(name=name, job=job, deps=deps, array=array[0] if array else None))
json.dump(state, open(path, 'w'))
print(job)
'''


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.bin = Path(self.tmp) / 'bin'
        self.bin.mkdir()
        for name, body in dict(squeue=SQUEUE, sacct=SACCT, sbatch=SBATCH).items():
            path = self.bin / name
            path.write_text(f'#!{sys.executable}\n{body}')
            path.chmod(path.stat().st_mode | stat.S_IEXEC)
        self.state_file = Path(self.tmp) / 'state.json'
        self.state_file.write_text(json.dumps(dict(jobs={}, submitted=[], next=1000)))
        self.root = Path(self.tmp) / 'run'

    def set_job(self, job, state):
        state_ = json.loads(self.state_file.read_text())
        state_['jobs'][str(job)] = dict(state=state)
        self.state_file.write_text(json.dumps(state_))

    def submitted(self):
        return json.loads(self.state_file.read_text())['submitted']

    def launch(self, tasks, extra=(), only='R,D', dry=False, resume=False, capture=False):
        """tasks: dict stage -> list of task dicts (id, depends, resources)."""
        def fake_records(stage, months, smoke):
            return [dict(commands=[['code/placeholder.py']], payload=dict(stage=stage), **t) for t in tasks.get(stage, [dict(id='0')])]
        argv = ['integrated_runner.py', '--run-root', str(self.root), '--raw-root', self.tmp, '--only', only, *extra]
        if dry:
            argv.append('--dry-run')
        if resume:
            argv.append('--resume')
        env = {'PATH': f'{self.bin}{os.pathsep}{os.environ["PATH"]}', 'FAKE_SLURM': str(self.state_file), 'USER': 'tester'}
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.dict(os.environ, env), mock.patch.object(sys, 'argv', argv), \
                mock.patch.object(ir, 'records', fake_records), mock.patch.object(ir.time, 'sleep', lambda s: None), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                ir.main()
                error = None
            except (RuntimeError, SystemExit) as exc:
                error = str(exc) + err.getvalue()
        items = [json.loads(line) for line in out.getvalue().splitlines() if line.startswith('{')]
        return error, items


def independent(count, **extra):
    return [dict(id=str(k), **extra) for k in range(count)]


class GroupPlanTests(unittest.TestCase):
    def test_parallel_groups_have_no_predecessors_without_declared_dependencies(self):
        groups, preds = ir.plan_groups(independent(10), 4, True)
        self.assertEqual([len(g) for g in groups], [4, 4, 2])
        self.assertEqual(preds, [[], [], []])

    def test_chain_mode_chains_every_group(self):
        _, preds = ir.plan_groups(independent(10), 4, False)
        self.assertEqual(preds, [[], [0], [1]])

    def test_declared_dependencies_become_predecessors(self):
        tasks = [dict(id='sel')] + [dict(id=f'fit{k}', depends=['sel']) for k in range(5)] + [dict(id='merge', depends=[f'fit{k}' for k in range(5)])]
        groups, preds = ir.plan_groups(tasks, 2, True)
        self.assertEqual([[t['id'] for t in g] for g in groups], [['sel'], ['fit0', 'fit1'], ['fit2', 'fit3'], ['fit4'], ['merge']])
        self.assertEqual(preds, [[], [0], [0], [0], [1, 2, 3]])

    def test_grouping_is_identical_in_both_modes(self):
        tasks = [dict(id='a')] + [dict(id=str(k), depends=['a']) for k in range(7)]
        names = lambda mode: [[t['id'] for t in g] for g in ir.plan_groups(tasks, 3, mode)[0]]
        self.assertEqual(names(True), names(False))


def node(tasks, cpus=1, deps=(), state='new', **extra):
    return dict(tasks=tasks, cpus=cpus, deps=list(deps), state=state, running=extra.pop('running', 0), **extra)


class ThrottleTests(unittest.TestCase):
    def test_single_array_gets_the_job_cap(self):
        self.assertEqual(ir.array_throttles([node(100)], 80, 32), {0: 32})

    def test_cpu_cap_counts_cpus_per_task(self):
        self.assertEqual(ir.array_throttles([node(100, cpus=4)], 80, 32), {0: 20})
        self.assertEqual(ir.array_throttles([node(100, cpus=8)], 80, 32), {0: 10})

    def test_independent_groups_share_the_caps(self):
        nodes = [node(8), node(8), node(8), node(8), node(8), node(3)]
        throttle = ir.array_throttles(nodes, 80, 32)
        self.assertLessEqual(sum(throttle.values()), 32)
        self.assertEqual(throttle[0], 5)

    def test_chained_arrays_do_not_split_the_cap(self):
        nodes = [node(100), node(100, deps=[0]), node(100, deps=[1])]
        self.assertEqual(ir.array_throttles(nodes, 80, 32), {0: 32, 1: 32, 2: 32})

    def test_antichain_sums_stay_under_both_caps(self):
        # four parallel 4-CPU groups and two parallel 1-CPU groups
        nodes = [node(40, cpus=4) for _ in range(4)] + [node(40) for _ in range(2)]
        throttle = ir.array_throttles(nodes, 80, 32)
        self.assertLessEqual(sum(throttle[i] for i in range(6)), 32)
        self.assertLessEqual(sum(throttle[i]*nodes[i]['cpus'] for i in range(6)), 80)

    def test_active_arrays_of_other_chains_reduce_the_budget(self):
        nodes = [node(8, state='active', running=8), node(40)]
        self.assertEqual(ir.array_throttles(nodes, 80, 32)[1], 24)

    def test_active_arrays_of_one_chain_count_once(self):
        nodes = [node(8, state='active', running=8, chain='D'), node(8, state='active', running=8, chain='D'), node(40)]
        self.assertEqual(ir.array_throttles(nodes, 80, 32)[2], 24)

    def test_comparable_active_arrays_are_ignored(self):
        nodes = [node(8, state='active', running=8), node(40, deps=[0])]
        self.assertEqual(ir.array_throttles(nodes, 80, 32)[1], 32)

    def test_completed_nodes_are_ignored_and_ceiling_applies(self):
        nodes = [node(8, state='complete'), node(40)]
        self.assertEqual(ir.array_throttles(nodes, 80, 32, max_running=5)[1], 5)

    def test_minimum_is_one_task(self):
        nodes = [node(1) for _ in range(50)]
        self.assertTrue(all(v == 1 for v in ir.array_throttles(nodes, 80, 32).values()))


class LaunchTests(Base):
    def test_parallel_groups_depend_only_on_the_previous_stage(self):
        error, _ = self.launch({'D': independent(20)}, ['--max-array-tasks', '4'])
        self.assertIsNone(error)
        sub = self.submitted()
        r = sub[0]
        groups = [s for s in sub if s['name'].startswith('fin516-D.')]
        self.assertEqual([s['name'] for s in groups], [f'fin516-D.{k}' for k in range(5)])
        for s in groups:
            self.assertEqual(s['deps'], [r['job']], s['name'])
        self.assertEqual(sum(int(s['array'].split('%')[1]) for s in groups), 20)

    def test_chain_mode_keeps_the_old_chain(self):
        error, _ = self.launch({'D': independent(12)}, ['--max-array-tasks', '4', '--group-mode', 'chain'])
        self.assertIsNone(error)
        groups = [s for s in self.submitted() if s['name'].startswith('fin516-D.')]
        self.assertEqual(groups[0]['deps'], [self.submitted()[0]['job']])
        self.assertEqual(groups[1]['deps'], [groups[0]['job']])
        self.assertEqual(groups[2]['deps'], [groups[1]['job']])

    def test_chain_stages_option_chains_only_that_stage(self):
        self.launch({'D': independent(8)}, ['--max-array-tasks', '4', '--chain-stages', 'D'])
        groups = [s for s in self.submitted() if s['name'].startswith('fin516-D.')]
        self.assertEqual(groups[1]['deps'], [groups[0]['job']])

    def test_real_task_dependencies_still_chain(self):
        tasks = [dict(id='sel')] + [dict(id=f'fit{k}', depends=['sel']) for k in range(6)] + [dict(id='merge', depends=[f'fit{k}' for k in range(6)])]
        error, _ = self.launch({'D': tasks}, ['--max-array-tasks', '3'], only='D')
        self.assertIsNone(error)
        by = {s['name'].split('-')[1]: s for s in self.submitted()}
        self.assertEqual(by['D.0']['deps'], [])
        self.assertEqual(by['D.1']['deps'], [by['D.0']['job']])
        self.assertEqual(by['D.2']['deps'], [by['D.0']['job']])
        self.assertEqual(sorted(by['D.3']['deps']), sorted([by['D.1']['job'], by['D.2']['job']]))

    def test_next_stage_waits_for_every_group_of_the_previous_stage(self):
        self.launch({'D': independent(8), 'E_features': independent(1)}, ['--max-array-tasks', '4'], only='D,E_features')
        by = {s['name'].split('-')[1]: s for s in self.submitted()}
        self.assertEqual(sorted(by['E_features.0']['deps']), sorted([by['D.0']['job'], by['D.1']['job']]))

    def test_cpu_cap_shapes_the_array(self):
        self.launch({'D': independent(40, resources=dict(cpus=4, mem='4G', time_seconds=3600))}, ['--max-array-tasks', '40'], only='D')
        self.assertEqual(self.submitted()[0]['array'], '0-39%20')
        self.root = Path(self.tmp) / 'second_run'
        self.launch({'D': independent(40)}, ['--max-array-tasks', '40', '--max-concurrent-jobs', '10'], only='D')
        self.assertEqual(self.submitted()[1]['array'], '0-39%10')

    def test_group_larger_than_submit_limit_is_rejected(self):
        error, _ = self.launch({'D': independent(3)}, ['--max-array-tasks', '101', '--site-submit-limit', '100'], dry=True)
        self.assertIn('submit limit', error)

    def test_submit_budget_wait_is_kept(self):
        calls = []
        real = ir.subprocess.run

        def throttled(cmd, *a, **k):
            if cmd[0] == 'sbatch' and len(calls) < 2:
                calls.append(1)
                return ir.subprocess.CompletedProcess(cmd, 1, '', 'sbatch: error: QOSMaxSubmitJobPerUserLimit')
            return real(cmd, *a, **k)
        with mock.patch.object(ir.subprocess, 'run', throttled):
            error, _ = self.launch({'D': independent(4)}, ['--max-array-tasks', '4'], only='D')
        self.assertIsNone(error)
        self.assertEqual(len(calls), 2)
        self.assertEqual(len(self.submitted()), 1)


class ChunkingTests(Base):
    def test_chunk_size_and_throttle_are_recorded(self):
        self.launch({'D': independent(10)}, ['--max-array-tasks', '4'], only='D')
        index = json.loads((self.root / 'work/job_index.json').read_text())
        self.assertEqual({k: v['chunk'] for k, v in index.items()}, {'D.0': 4, 'D.1': 4, 'D.2': 4})
        self.assertTrue(all('throttle' in v and 'job_id' in v and 'tasks' in v for v in index.values()))
        self.assertFalse(any(v['chained'] for v in index.values()))
        plan = json.loads((self.root / 'work/submission.json').read_text())
        self.assertEqual([p['chunk_size'] for p in plan], [4, 4, 4])

    def test_resume_reuses_recorded_chunking_and_applies_new_size_to_new_stages(self):
        self.launch({'D': independent(10), 'DA': independent(10)}, ['--max-array-tasks', '4'], only='D')
        index = json.loads((self.root / 'work/job_index.json').read_text())
        for entry in index.values():
            self.set_job(entry['job_id'], 'RUNNING')
        error, items = self.launch({'D': independent(10), 'DA': independent(10)}, ['--max-array-tasks', '5'], only='D,DA', dry=True, resume=True)
        self.assertIsNone(error)
        d = [i for i in items if i['node'].startswith('D.')]
        da = [i for i in items if i['node'].startswith('DA.')]
        self.assertEqual([(i['tasks'], i['chunk_source']) for i in d], [(4, 'recorded')] * 2 + [(2, 'recorded')])
        self.assertTrue(all(i.get('reused_active_job') for i in d))
        self.assertEqual([(i['tasks'], i['chunk_source'], i['chunk_size']) for i in da], [(5, 'new', 5), (5, 'new', 5)])
        self.assertEqual(len(self.submitted()), 3, 'dry-run must not submit')

    def test_legacy_job_index_without_chunk_uses_legacy_size_and_is_backfilled(self):
        (self.root / 'work').mkdir(parents=True)
        legacy = {f'D.{k}': dict(job_id=str(500+k), tasks=n) for k, n in enumerate([8, 8, 4])}
        (self.root / 'work/job_index.json').write_text(json.dumps(legacy))
        for k in range(3):
            self.set_job(500 + k, 'RUNNING')
        error, items = self.launch({'D': independent(20)}, ['--max-array-tasks', '32'], only='D', resume=True)
        self.assertIsNone(error)
        self.assertEqual([i['tasks'] for i in items], [8, 8, 4])
        self.assertTrue(all(i['chunk_source'] == 'legacy' for i in items))
        index = json.loads((self.root / 'work/job_index.json').read_text())
        self.assertEqual({v['chunk'] for v in index.values()}, {8})
        self.assertTrue(all(v['chained'] for v in index.values()))
        self.assertEqual(self.submitted(), [])

    def test_legacy_mismatch_stops(self):
        (self.root / 'work').mkdir(parents=True)
        (self.root / 'work/job_index.json').write_text(json.dumps({'D.0': dict(job_id='500', tasks=6)}))
        error, _ = self.launch({'D': independent(20)}, ['--max-array-tasks', '32'], only='D', resume=True, dry=True)
        self.assertIn('Recorded chunking of D.0', error)

    def test_legacy_active_chain_limits_budget_but_new_groups_run_in_parallel(self):
        (self.root / 'work').mkdir(parents=True)
        legacy = {f'D.{k}': dict(job_id=str(500+k), tasks=8) for k in range(2)}
        (self.root / 'work/job_index.json').write_text(json.dumps(legacy))
        for k in range(2):
            self.set_job(500 + k, 'RUNNING')
        error, items = self.launch({'D': independent(40)}, [], only='D', resume=True, dry=True)
        self.assertIsNone(error)
        new = [i for i in items if 'throttle' in i]
        self.assertEqual([i['node'] for i in new], ['D.2', 'D.3', 'D.4'])
        self.assertTrue(all(i['dependencies'] == [] for i in new))
        self.assertLessEqual(sum(i['throttle'] for i in new) + 8, 32)


if __name__ == '__main__':
    unittest.main()
