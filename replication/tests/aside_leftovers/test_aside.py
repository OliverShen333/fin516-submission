"""automatic aside of the unreceipted leftovers of failed tasks before a retry.

Real file systems, the real launcher main() against the fake sbatch shim (tests/launcher_dependencies, tests/dependency_resolution) and the real
pipeline/task.py in a subprocess. Shapes: eight month records of slopes_direct, H16 and replacement.5
(exclusive step logs), plus one fixture per writer family of the S2 survey.
"""
import contextlib
import hashlib
import io
import json
import multiprocessing
import os
import subprocess
import sys
import time
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
PACKAGE = HERE.parents[1]
sys.path.insert(0, str(PACKAGE / 'tests/dependency_resolution'))
sys.path.insert(0, str(PACKAGE / 'pipeline'))
import fake_cluster as fc  # noqa: E402
from fake_cluster import Base, ir  # noqa: E402
import aside  # noqa: E402

S2_PARENTS = json.loads((PACKAGE / 'pipeline/stages.json').read_text())['stages']['S2']['parents']
MONTHS = ['2021-0%d' % k for k in range(1, 9)]
WRITER = HERE / 'exclusive_writer.py'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def make_task(stage, node, task_id, **extra):
    task = dict(id=task_id, depends=[], commands=[['code/placeholder.py']], stage=stage, node=node, smoke=False, prerequisites=[])
    task.update(extra)
    return task


def write_node_file(root, node, tasks):
    path = Path(root) / 'work/tasks' / (node + '.json')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(tasks))


def write_receipt(root, task, outputs):
    label = task['node'] + '.' + task['id'].replace('/', '_')
    path = Path(root) / 'work/receipts' / (label + '.json')
    path.parent.mkdir(parents=True, exist_ok=True)
    entries = {}
    for relative in outputs:
        file = Path(root) / relative
        entries[relative] = dict(bytes=file.stat().st_size, sha256=sha(file))
    path.write_text(json.dumps(dict(stage=task['stage'], task=task, status='succeeded', outputs=entries)))


def put(root, relative, text='x'):
    path = Path(root) / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def exclusive_create(path, text='new'):
    with Path(path).open('x') as stream:
        stream.write(text)


class AsideBase(Base):
    def setUp(self):
        super().setUp()
        self.root = Path(self.tmp) / 'run'
        (self.root / 'work/receipts').mkdir(parents=True)
        self.slopes = 'results/2026-12-08_slopes_direct'

    def s2_tasks(self, ids=range(3, 11)):
        return [make_task('S2', 'S2.3', 'slopes_direct.run.%d' % k, parents=S2_PARENTS) for k in ids]

    def leftovers(self, tasks, **kwargs):
        mover = aside.Leftovers(self.root, universe=kwargs.pop('universe', tasks), **kwargs)
        return mover.clear(tasks, 'test')

    def manifest(self, report, name):
        return json.loads((self.root / report['tasks'][name]['manifest']).read_text())


class Failure14Shape(AsideBase):
    """Eight unreceipted month records of slopes_direct: the retry used to stop with FileExistsError."""

    def test_eight_month_records_are_moved_and_listed_and_the_retry_succeeds(self):
        tasks = self.s2_tasks()
        for month in MONTHS:
            put(self.root, f'{self.slopes}/checks/inputs_slopes_{month}.json', 'record ' + month)
        put(self.root, f'{self.slopes}/checks/.inputs_slopes_2021-07.json.abc.partial', 'half')
        with self.assertRaises(FileExistsError):
            exclusive_create(self.root / self.slopes / f'checks/inputs_slopes_{MONTHS[0]}.json')
        report = self.leftovers(tasks)
        self.assertEqual(report['moved'], 9)
        self.assertEqual(len(report['tasks']), 1, 'every file is attributed to exactly one task of the identical group')
        name = next(iter(report['tasks']))
        manifest = self.manifest(report, name)
        self.assertEqual(manifest['status'], 'moved')
        self.assertEqual(manifest['reason'], 'test')
        listed = {f['path'] for f in manifest['files']}
        self.assertEqual(listed, {f'{self.slopes}/checks/inputs_slopes_{m}.json' for m in MONTHS} | {f'{self.slopes}/checks/.inputs_slopes_2021-07.json.abc.partial'})
        for item in manifest['files']:
            moved = self.root / item['aside']
            self.assertTrue(moved.is_file())
            self.assertFalse((self.root / item['path']).exists())
            self.assertEqual(item['sha256'], sha(moved))
            self.assertEqual(item['bytes'], moved.stat().st_size)
            self.assertTrue(item['moved'])
            self.assertRegex(item['aside'], r'^aside/\d{8}T\d{6}Z/S2\.3\.slopes_direct\.run\.\d+/results/')
        for month in MONTHS:
            exclusive_create(self.root / self.slopes / f'checks/inputs_slopes_{month}.json')

    def test_second_planning_is_idempotent(self):
        tasks = self.s2_tasks()
        put(self.root, f'{self.slopes}/checks/inputs_slopes_2021-01.json')
        first = self.leftovers(tasks)
        second = self.leftovers(tasks)
        self.assertEqual(first['moved'], 1)
        self.assertEqual(second, dict(tasks={}, moved=0, deferred=0, bytes=0, manifests=[]))
        self.assertEqual(len(list((self.root / 'aside').rglob('*.manifest.json'))), 1)

    def test_dry_run_moves_nothing(self):
        put(self.root, f'{self.slopes}/checks/inputs_slopes_2021-01.json')
        report = self.leftovers(self.s2_tasks(), dry_run=True)
        self.assertEqual(report['moved'], 1)
        self.assertTrue((self.root / self.slopes / 'checks/inputs_slopes_2021-01.json').is_file())
        self.assertFalse((self.root / 'aside').exists())


class StepLogShapes(AsideBase):
    """H16 and replacement.5: exclusive step logs below work/logs/models_<stage> that no declared path covers."""

    def step_task(self, stage, node, task_id, step, **extra):
        return make_task(stage, node, task_id, commands=[['code/03_features_models/final23_models/pipeline.py', '--stage', stage, '--step', str(step)]], **extra)

    def test_h16_core_fit_step_log_is_moved_other_steps_stay(self):
        a = self.step_task('H16', 'H16.4', 'core-fit-0', 62, parents=['data:derived/signal_dataset_v1/wf_v16_lasso'])
        b = self.step_task('H16', 'H16.4', 'core-fit-1', 63, parents=['data:derived/signal_dataset_v1/wf_v16_lasso'])
        logs = 'work/logs/models_H16'
        for step, name in [(62, 'lasso_v16_core_fit'), (63, 'lasso_v16_core_fit'), (64, 'lasso_v16_core_fit')]:
            for ext in ('log', 'time', 'json'):
                put(self.root, f'{logs}/{step:04d}_{name}.{ext}')
        put(self.root, 'data/derived/signal_dataset_v1/wf_v16_lasso/core/win01.pkl')
        report = self.leftovers([b], universe=[a, b])
        moved = {f['path'] for f in report['tasks']['H16.4.core-fit-1']['files']}
        self.assertEqual(moved, {f'{logs}/0063_lasso_v16_core_fit.{e}' for e in ('log', 'time', 'json')} | {'data/derived/signal_dataset_v1/wf_v16_lasso/core/win01.pkl'})
        for step in (62, 64):
            self.assertTrue((self.root / f'{logs}/{step:04d}_lasso_v16_core_fit.log').is_file(), 'logs of other steps are not this task\'s')

    def test_replacement5_retry_with_capture_changes_keeps_earlier_phases(self):
        outputs = ['data:derived/signal_dataset_v1/wf_v28_rerun23_models_features/', 'results/2026-12-05_rerun23_models_features']
        earlier = self.step_task('replacement', 'replacement.0', '0', 0, outputs=outputs, capture_changes=True)
        retry = self.step_task('replacement', 'replacement.5', '97', 97, outputs=outputs, capture_changes=True)
        kept = put(self.root, 'results/2026-12-05_rerun23_models_features/tables/phase0.csv')
        write_receipt(self.root, earlier, ['results/2026-12-05_rerun23_models_features/tables/phase0.csv'])
        put(self.root, 'work/logs/models_replacement/0097_rerun23_models_legacy_tables.log')
        put(self.root, 'work/logs/models_replacement/0097_rerun23_models_legacy_tables.json')
        put(self.root, 'results/2026-12-05_rerun23_models_features/tables/phase97_partial.csv')
        report = self.leftovers([retry], universe=[earlier, retry])
        moved = {f['path'] for f in report['tasks']['replacement.5.97']['files']}
        self.assertEqual(moved, {'work/logs/models_replacement/0097_rerun23_models_legacy_tables.log', 'work/logs/models_replacement/0097_rerun23_models_legacy_tables.json',
                                 'results/2026-12-05_rerun23_models_features/tables/phase97_partial.csv'})
        self.assertTrue(kept.is_file())
        with self.assertRaises(FileNotFoundError):
            (self.root / 'work/logs/models_replacement/0097_rerun23_models_legacy_tables.log').open('r')
        exclusive_create(self.root / 'work/logs/models_replacement/0097_rerun23_models_legacy_tables.log')


class Ownership(AsideBase):
    def test_file_owned_by_a_receipt_of_another_task_stays(self):
        owner = make_task('S1', 'S1.4', 'supp23.composition.27', parents=[f'{self.slopes}/tables'])
        mine = make_task('S2', 'S2.3', 'slopes_direct.run.3', parents=S2_PARENTS)
        owned = put(self.root, f'{self.slopes}/tables/owned.csv')
        stray = put(self.root, f'{self.slopes}/checks/stray.json')
        write_receipt(self.root, owner, [f'{self.slopes}/tables/owned.csv'])
        report = self.leftovers([mine], universe=[owner, mine])
        self.assertEqual([f['path'] for f in report['tasks']['S2.3.slopes_direct.run.3']['files']], [f'{self.slopes}/checks/stray.json'])
        self.assertTrue(owned.is_file())
        self.assertFalse(stray.exists())

    def test_task_with_a_valid_receipt_loses_nothing(self):
        done = make_task('S2', 'S2.3', 'slopes_direct.run.3', parents=S2_PARENTS)
        files = [f'{self.slopes}/checks/inputs_slopes_{m}.json' for m in MONTHS]
        for f in files:
            put(self.root, f)
        write_receipt(self.root, done, files)
        report = self.leftovers([done])
        self.assertEqual(report['moved'], 0)
        self.assertTrue(all((self.root / f).is_file() for f in files))
        self.assertFalse((self.root / 'aside').exists())

    def test_unreceipted_file_below_a_receipted_task_of_another_stage_is_refused(self):
        other = make_task('S1', 'S1.4', 'x.0', parents=[self.slopes])
        mine = make_task('S2', 'S2.3', 'slopes_direct.run.3', parents=[self.slopes])
        put(self.root, 'results/other.csv')
        write_receipt(self.root, other, ['results/other.csv'])
        stray = put(self.root, f'{self.slopes}/checks/unknown.json')
        with self.assertRaisesRegex(aside.AsideRefused, r'S1\.4\.x\.0 .*valid receipt.*Nothing was moved'):
            self.leftovers([mine], universe=[other, mine])
        self.assertTrue(stray.is_file())

    def test_unreadable_receipt_refuses(self):
        put(self.root, 'work/receipts/S1.4.broken.json', '{not json')
        put(self.root, f'{self.slopes}/checks/a.json')
        with self.assertRaisesRegex(aside.AsideRefused, 'cannot be read'):
            self.leftovers(self.s2_tasks()[:1])

    def test_symlinks_inputs_and_bookkeeping_are_never_moved(self):
        mine = make_task('S2', 'S2.3', 'slopes_direct.run.3', parents=[self.slopes, 'work:receipts', 'work:task-locks', 'data:inputs'])
        put(self.root, 'work/receipts/init.0.0.json', '{}')
        put(self.root, 'data/inputs/old_input.csv')
        os.utime(self.root / 'data/inputs/old_input.csv', (1, 1))
        (self.root / self.slopes).mkdir(parents=True)
        target = put(self.root, 'elsewhere.csv')
        (self.root / self.slopes / 'link.csv').symlink_to(target)
        lock = put(self.root, 'work/task-locks/S2.slopes_direct.run.3.lock', '')
        report = self.leftovers([mine])
        self.assertEqual(report['moved'], 0)
        self.assertTrue(lock.is_file() and (self.root / 'data/inputs/old_input.csv').is_file() and (self.root / self.slopes / 'link.csv').is_symlink())

    def test_scoped_task_moves_only_its_own_month(self):
        outputs = ['results/2026-12-08_slopes_direct']
        mine = make_task('S2', 'S2.3', 'a', outputs=outputs, payload=dict(month='2021-02'))
        sibling = make_task('S2', 'S2.3', 'b', outputs=outputs, payload=dict(month='2021-03'))
        put(self.root, f'{self.slopes}/checks/inputs_2021-02.json')
        theirs = put(self.root, f'{self.slopes}/checks/inputs_2021-03.json')
        report = self.leftovers([mine], universe=[mine, sibling])
        self.assertEqual([f['path'] for f in report['tasks']['S2.3.a']['files']], [f'{self.slopes}/checks/inputs_2021-02.json'])
        self.assertTrue(theirs.is_file())


def hold_lock(path, ready, release):
    """A live task: takes its task lock and keeps it until released (a separate process, as on the cluster)."""
    import fcntl
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = path.open('a')
    fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
    ready.set()
    release.wait(60)
    stream.close()


def start_task(root, task, queue, delay, live_count):
    """What task.py does at start: own lock, aside, then write exclusive files for `live_count` seconds."""
    sys.path.insert(0, str(PACKAGE / 'pipeline'))
    import fcntl
    import aside as module
    root = Path(root)
    time.sleep(delay)
    lock = (root / 'work/task-locks' / module.lock_name(task))
    lock.parent.mkdir(parents=True, exist_ok=True)
    stream = lock.open('a')
    fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
    report = module.Leftovers(root, actor='task', job_id='1').clear([task], 'race')
    mine = [root / task['outputs'][0] / ('live_%s_%d.csv' % (task['id'], k)) for k in range(live_count)]
    for path in mine:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('x') as f:
            f.write('live')
        time.sleep(0.05)
    queue.put((task['id'], report['moved'], report['deferred'], [p.name for p in mine]))
    stream.close()


class Concurrency(AsideBase):
    OUT = 'results/2026-12-08_slopes_direct'

    def pair(self):
        a = make_task('S2', 'S2.3', 'a', outputs=[self.OUT])
        b = make_task('S2', 'S2.3', 'b', outputs=[self.OUT])
        write_node_file(self.root, 'S2.3', [a, b])
        return a, b

    def test_a_live_neighbour_keeps_its_files_and_the_retry_defers(self):
        a, b = self.pair()
        live = put(self.root, f'{self.OUT}/live_a.csv', 'being written by a')
        left = put(self.root, f'{self.OUT}/old.csv', 'leftover')
        ready, release = multiprocessing.Event(), multiprocessing.Event()
        proc = multiprocessing.Process(target=hold_lock, args=(self.root / 'work/task-locks' / aside.lock_name(a), ready, release))
        proc.start()
        try:
            self.assertTrue(ready.wait(30))
            report = aside.Leftovers(self.root, actor='task').clear([b], 'race')
            self.assertEqual(report['moved'], 0)
            self.assertEqual(report['deferred'], 2)
            self.assertTrue(live.is_file() and left.is_file())
            self.assertIn('live task may own it: S2.3.a', json.dumps(report))
        finally:
            release.set()
            proc.join(30)
        report = aside.Leftovers(self.root, actor='task').clear([b], 'after')
        self.assertEqual(report['moved'], 2, 'once the neighbour is gone its files are leftovers like any other')

    def test_two_tasks_starting_together_never_move_each_others_files(self):
        a, b = self.pair()
        for k in range(6):
            put(self.root, f'{self.OUT}/old{k}.csv')
        queue = multiprocessing.Queue()
        procs = [multiprocessing.Process(target=start_task, args=(str(self.root), t, queue, d, 12)) for t, d in ((a, 0.0), (b, 0.0))]
        for p in procs:
            p.start()
        results = [queue.get(timeout=60) for _ in procs]
        for p in procs:
            p.join(30)
        for task_id, moved, deferred, names in results:
            for name in names:
                self.assertTrue((self.root / self.OUT / name).is_file(), 'live file of %s was moved away' % task_id)
        self.assertEqual(sum(r[1] for r in results), 6 - sum(1 for k in range(6) if (self.root / self.OUT / ('old%d.csv' % k)).exists()))
        self.assertFalse(any(p.exitcode for p in procs))

    def test_the_task_starting_second_does_not_touch_the_first_ones_new_files(self):
        a, b = self.pair()
        put(self.root, f'{self.OUT}/old.csv')
        queue = multiprocessing.Queue()
        pa = multiprocessing.Process(target=start_task, args=(str(self.root), a, queue, 0.0, 40))
        pb = multiprocessing.Process(target=start_task, args=(str(self.root), b, queue, 0.5, 5))
        pa.start()
        pb.start()
        results = {r[0]: r for r in (queue.get(timeout=60) for _ in range(2))}
        pa.join(30)
        pb.join(30)
        self.assertEqual(results['a'][1], 1, 'the first task moved the old leftover')
        self.assertEqual(results['b'][1], 0)
        for names in (results['a'][3], results['b'][3]):
            for name in names:
                self.assertTrue((self.root / self.OUT / name).is_file())


class Launcher(AsideBase):
    """The real launcher main() with the fake scheduler: leftovers are moved before sbatch, and only then."""

    def setUp(self):
        super().setUp()
        (self.root / 'work/receipts').mkdir(parents=True, exist_ok=True)
        (self.root / 'work/job_index.json').write_text('{}')
        self.submit_order = []

    def records(self, stage, months, smoke):
        return [dict(id='slopes_direct.run.%d' % k, commands=[['code/placeholder.py']], depends=[]) for k in range(3, 11)]

    def launch(self, resume=True, dry_run=False, extra=(), only='S2', records=None):
        self.shim.load()
        argv = ['integrated_runner.py', '--run-root', str(self.root), '--raw-root', self.tmp, '--only', only, '--max-array-tasks', '8',
                *(['--resume'] if resume else []), *(['--dry-run'] if dry_run else []), *extra]
        out, err = io.StringIO(), io.StringIO()
        real_run = ir.subprocess.run
        outer = self

        def run(cmd, *a, **k):
            if cmd and cmd[0] == 'sbatch':
                outer.submit_order.append(sorted(str(p.relative_to(outer.root)) for p in (outer.root / outer.slopes / 'checks').glob('*')))
            return real_run(cmd, *a, **k)
        with mock.patch.dict(ir.os.environ, self.shim.env()), mock.patch.object(sys, 'argv', argv),\
                mock.patch.object(ir, 'records', records or self.records), mock.patch.object(ir.subprocess, 'run', run),\
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                ir.main()
                error = None
            except RuntimeError as exc:
                error = str(exc)
        lines = [json.loads(x) for x in out.getvalue().splitlines() if x.startswith('{')]
        return error, lines, err.getvalue()

    def test_failure14_resume_moves_the_eight_files_before_sbatch(self):
        for month in MONTHS:
            put(self.root, f'{self.slopes}/checks/inputs_slopes_{month}.json', month)
        error, lines, _ = self.launch()
        self.assertIsNone(error)
        line = next(x for x in lines if x['node'] == 'S2.0')
        self.assertEqual(line['aside']['files'], 8)
        self.assertEqual(self.submit_order, [[]], 'sbatch ran after the files were gone')
        manifests = list((self.root / 'aside').rglob('*.manifest.json'))
        self.assertEqual(len(manifests), 1)
        body = json.loads(manifests[0].read_text())
        self.assertEqual(sorted(f['path'] for f in body['files']), sorted(f'{self.slopes}/checks/inputs_slopes_{m}.json' for m in MONTHS))
        self.assertEqual(body['moved_by'], 'launcher')
        for month in MONTHS:
            exclusive_create(self.root / self.slopes / f'checks/inputs_slopes_{month}.json')

    def test_dry_run_reports_but_moves_nothing_and_adds_no_key_without_leftovers(self):
        error, lines, _ = self.launch(dry_run=True)
        self.assertIsNone(error)
        self.assertNotIn('aside', lines[0])
        for month in MONTHS:
            put(self.root, f'{self.slopes}/checks/inputs_slopes_{month}.json', month)
        error, lines, _ = self.launch(dry_run=True)
        self.assertEqual(lines[0]['aside']['files'], 8)
        self.assertEqual(len(list((self.root / self.slopes / 'checks').glob('*'))), 8)
        self.assertFalse((self.root / 'aside').exists())

    def test_files_shared_by_several_nodes_are_reported_and_moved_once(self):
        for month in MONTHS:
            put(self.root, f'{self.slopes}/checks/inputs_slopes_{month}.json', month)
        error, lines, _ = self.launch(dry_run=True, extra=['--max-array-tasks', '2'])
        self.assertIsNone(error)
        reported = [(x['node'], x['aside']['files']) for x in lines if 'aside' in x]
        self.assertEqual(reported, [('S2.0', 8)], 'the later nodes of the stage share the same parents')
        error, lines, _ = self.launch(extra=['--max-array-tasks', '2'])
        self.assertIsNone(error)
        self.assertEqual(len(list((self.root / 'aside').rglob('*.manifest.json'))), 1)

    def test_manual_listing_names_leftovers_of_tasks_without_receipts(self):
        error, lines, _ = self.launch()
        self.assertIsNone(error)
        put(self.root, f'{self.slopes}/checks/inputs_slopes_2021-05.json')
        done = subprocess.run([sys.executable, str(PACKAGE / 'pipeline/aside.py'), '--run-root', str(self.root)], capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(json.loads(done.stdout)['files'], 1)
        self.assertTrue((self.root / self.slopes / 'checks/inputs_slopes_2021-05.json').is_file(), 'listing only')

    def test_planning_twice_is_idempotent_and_a_receipted_node_is_untouched(self):
        for month in MONTHS:
            put(self.root, f'{self.slopes}/checks/inputs_slopes_{month}.json', month)
        self.launch()
        error, lines, _ = self.launch(extra=[])
        self.assertIsNone(error)
        self.assertEqual(len(list((self.root / 'aside').rglob('*.manifest.json'))), 1)

    def test_receipted_tasks_are_not_replanned_and_keep_their_files(self):
        error, lines, _ = self.launch()
        self.assertIsNone(error)
        fc.write_receipts(self.root, 'S2.0', 1)
        for month in MONTHS:
            put(self.root, f'{self.slopes}/checks/inputs_slopes_{month}.json', month)
        # every task of the node now has a valid receipt: the node is complete, nothing is replanned or moved
        error, lines, _ = self.launch()
        self.assertIsNone(error)
        self.assertEqual(len(list((self.root / self.slopes / 'checks').glob('*'))), 8)
        self.assertFalse((self.root / 'aside').exists())

    def test_refusal_stops_a_real_launch_and_only_warns_in_a_dry_run(self):
        other = make_task('H8', 'H8.0', 'h8', parents=[self.slopes])
        put(self.root, 'results/other.csv')
        write_receipt(self.root, other, ['results/other.csv'])
        write_node_file(self.root, 'H8.0', [other])
        put(self.root, f'{self.slopes}/checks/unknown.json')
        error, lines, err = self.launch(dry_run=True)
        self.assertIsNone(error)
        self.assertIn('a real launch would refuse', err)
        self.assertIn('refused', lines[0]['aside'])
        error, lines, _ = self.launch()
        self.assertRegex(error, r'Ownership is ambiguous')
        self.assertTrue((self.root / self.slopes / 'checks/unknown.json').is_file())
        self.assertEqual(self.submit_order, [])

    def test_a_running_job_of_another_node_defers_its_files(self):
        """Another node's job is RUNNING in the scheduler (and holds no lock): its files stay, the plan line says deferred."""
        mine = [make_task('S2', 'S2.1', 'x', parents=[self.slopes])]
        running = make_task('S2', 'S2.0', 'y', parents=[self.slopes])
        write_node_file(self.root, 'S2.0', [running])
        (self.root / 'work/job_index.json').write_text(json.dumps({'S2.0': dict(job_id='777', tasks=1, chunk=8, throttle=1)}))
        self.shim.set_job('777', 'RUNNING', True, True)
        live = put(self.root, f'{self.slopes}/checks/being_written.json')
        with mock.patch.dict(os.environ, self.shim.env()):
            def node_running(task):
                return task['node'] == 'S2.0'
            report = aside.Leftovers(self.root, universe=mine + [running], running=node_running).clear(mine, 'test')
        self.assertEqual(report['moved'], 0)
        self.assertEqual(report['deferred'], 1)
        self.assertTrue(live.is_file())


class WriterFamilies(AsideBase):
    """One fixture per exclusive-create writer family of the S2 survey: a final file and a .partial of the failed attempt."""

    FAMILIES = {
        'slopes_direct': 'results/2026-12-08_slopes_direct', 'role_lags': 'results/2026-12-08_role_lags',
        'scale_diag': 'results/2026-12-08_scale_diag/tables', 'od_interact': 'results/2026-12-08_od_interact/tables',
        'event_def_sens': 'results/2026-12-08_event_def_sens/tables', 'ffill_entry': 'results/2026-12-08_ffill_entry',
        'leg_data': 'results/2026-12-08_leg_data/tables', 'pred_fall': 'results/2026-12-06_pred_fall',
        'ic2124': 'results/2026-12-06_ic2124', 'ratio_robust': 'results/2026-12-06_ratio_robust/tables',
        'binance_tick': 'results/2026-12-06_binance_tick', 'sensitivity': 'results/2026-12-06_sensitivity/tables',
        'ratio_robust_data': 'data/ratio_robust_20261206', 'ffill_entry_data': 'data/derived/ffill_entry_20261208',
        'event_def_sens_data': 'data/derived/event_def_sens_20261208',
    }

    def test_every_family_directory_is_a_declared_parent_of_the_stage(self):
        declared = {p.replace('data:', 'data/') for p in S2_PARENTS}
        for family, directory in self.FAMILIES.items():
            self.assertTrue(any(directory == d or directory.startswith(d + '/') for d in declared), family)

    def test_each_family_retry_succeeds_after_the_aside(self):
        task = make_task('S2', 'S2.5', 'family', parents=S2_PARENTS)
        written = []
        for family, directory in self.FAMILIES.items():
            for name in ('result_%s.csv' % family, '.result_%s.csv.k3j.partial' % family, 'part_%s.parquet.tmp' % family, 'checks/inputs_%s_2021-01.json' % family):
                written.append(put(self.root, directory + '/' + name))
            with self.assertRaises(FileExistsError):
                exclusive_create(self.root / directory / ('result_%s.csv' % family))
        report = self.leftovers([task])
        self.assertEqual(report['moved'], len(written))
        for family, directory in self.FAMILIES.items():
            exclusive_create(self.root / directory / ('result_%s.csv' % family))
            exclusive_create(self.root / directory / ('checks/inputs_%s_2021-01.json' % family))

    def test_families_without_markers_are_handled_the_same_way(self):
        task = make_task('S2', 'S2.5', 'family', parents=S2_PARENTS)
        names = ['lead_ic2026', 'lead_d_base', 'block_sens', 'p2_spotled', 'zero_share']
        for name in names:
            put(self.root, 'results/2026-12-08_%s/tables/x.csv' % name if name != 'lead_ic2026' else 'results/2026-12-07_lead_ic2026/x.csv')
        report = self.leftovers([task])
        self.assertEqual(report['moved'], 5)


class WrapperEndToEnd(unittest.TestCase):
    """The real pipeline/task.py in a subprocess: a failing first attempt, then a retry that finds the aside already done."""

    def setUp(self):
        import tempfile
        import shutil
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.root = self.tmp / 'run'
        for kind in ('data', 'results', 'work', 'paper'):
            (self.root / kind).mkdir(parents=True)
        (self.root / 'work/environment.json').write_text('{}')
        self.out = 'results/fix14_probe'
        self.task = make_task('ASIDE_PROBE', 'ASIDE_PROBE.0', '0', commands=[['tests/aside_leftovers/exclusive_writer.py', str(self.root / self.out)]],
                              outputs=[self.out], parents=[self.out], months=[], payload={})

    def run_task(self, fail):
        taskfile = self.root / 'work/tasks/ASIDE_PROBE.0.json'
        write_node_file(self.root, 'ASIDE_PROBE.0', [self.task])
        env = {k: v for k, v in os.environ.items() if not k.startswith('FIN516_')}
        env.update(SLURM_JOB_ID='4242', FIN516_RUN_ROOT=str(self.root), FIN516_DATA_DIR=str(self.root / 'data'), FIN516_RESULTS_DIR=str(self.root / 'results'),
                   FIN516_WORK_DIR=str(self.root / 'work'), FIN516_PAPER_DIR=str(self.root / 'paper'), FIN516_FAIL='1' if fail else '0',
                   FIN516_PACKAGE_DIR=str(PACKAGE), PYTHONPATH='')
        return subprocess.run([sys.executable, str(PACKAGE / 'pipeline/task.py'), str(taskfile)], env=env, capture_output=True, text=True, cwd=str(PACKAGE))

    def test_retry_after_a_failed_attempt_succeeds_and_records_the_aside(self):
        first = self.run_task(fail=True)
        self.assertNotEqual(first.returncode, 0)
        failure = self.root / 'work/failures/ASIDE_PROBE.0.0.json'
        self.assertTrue(failure.is_file())
        written = sorted(p.name for p in (self.root / self.out).iterdir())
        self.assertEqual(written, ['month_a.json', 'month_b.json'])
        second = self.run_task(fail=False)
        self.assertEqual(second.returncode, 0, second.stderr[-2000:])
        receipt = json.loads((self.root / 'work/receipts/ASIDE_PROBE.0.0.json').read_text())
        self.assertEqual(receipt['aside']['files'], 2)
        manifest = json.loads((self.root / receipt['aside']['manifests'][0]).read_text())
        self.assertEqual(manifest['moved_by'], 'task')
        self.assertEqual(manifest['job_id'], '4242')
        self.assertEqual(sorted(p.name for p in (self.root / self.out).iterdir()), ['month_a.json', 'month_b.json', 'month_c.json'])
        self.assertEqual(sorted(receipt['outputs']), sorted(self.out + '/' + n for n in ('month_a.json', 'month_b.json', 'month_c.json')))

    def test_first_attempt_does_not_look_for_leftovers(self):
        result = self.run_task(fail=False)
        self.assertEqual(result.returncode, 0, result.stderr[-2000:])
        receipt = json.loads((self.root / 'work/receipts/ASIDE_PROBE.0.0.json').read_text())
        self.assertNotIn('aside', receipt)


class SourceScopeTests(unittest.TestCase):
    def test_aside_is_infrastructure_not_numerical(self):
        sys.path.insert(0, str(PACKAGE / 'pipeline'))
        import source_scope
        files = source_scope.all_numerical_files(PACKAGE)
        for name in ('pipeline/aside.py', 'pipeline/task.py', 'pipeline/integrated_runner.py'):
            self.assertNotIn(name, files)
        self.assertTrue(source_scope.infrastructure_source()['files'].get('pipeline/aside.py'))


if __name__ == '__main__':
    unittest.main()
