"""resource requests are scheduling data outside every numerical hash; layout links follow the release checkout."""
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(PACKAGE/'pipeline'), str(PACKAGE/'tests/launcher_concurrency')]
import adapters  # noqa: E402
import layout_links  # noqa: E402
import source_binding  # noqa: E402
import source_scope  # noqa: E402
import stage_resources  # noqa: E402
from test_launcher_concurrency import Base  # noqa: E402

GRAPH = json.loads((PACKAGE/'pipeline/stages.json').read_text())
STAGES = GRAPH['stages']
MONTHS = [f'{y}-{m:02d}' for y in range(2020, 2027) for m in range(1, 13) if (y, m) < (2026, 12)]


def seconds(text):
    h, m, s = map(int, text.split(':'))
    return h*3600+m*60+s


class Resources(unittest.TestCase):
    def test_requested_values(self):
        for stage in ['C', 'H16', 'replacement', 'H4', 'H8', 'H9', 'H13']:
            self.assertEqual(STAGES[stage]['resources']['mem'], '24G', stage)
        for stage, limit in dict(H17='03:00:00', M='03:00:00', cumret='02:00:00', Q1='04:00:00', Q2='04:00:00', MD='04:00:00',
                                 S1='04:00:00', S2='04:00:00', O_post='04:00:00', O_descriptive='04:00:00').items():
            self.assertEqual(STAGES[stage]['resources']['time'], limit, stage)

    def test_task_lists_follow_the_stage_time(self):
        for stage in ['Q1', 'Q2', 'MD', 'S1', 'S2']:
            tasks = adapters.records(stage, MONTHS, False)
            times = {t['resources']['time_seconds'] for t in tasks if t.get('resources')}
            self.assertEqual(times, {seconds(STAGES[stage]['resources']['time'])}, stage)
        self.assertEqual(stage_resources.time_seconds('H17'), 3*3600)

    def test_split_tasks_inherit_the_stage_memory(self):
        for stage in ['C', 'H16', 'replacement']:
            tasks = adapters.records(stage, MONTHS, False)
            self.assertGreater(len(tasks), 1)
            self.assertFalse([t for t in tasks if t.get('resources')], stage)  # the stage request applies to every split task

    def test_resources_are_outside_every_numerical_scope(self):
        for stage in GRAPH['stage_order']:
            self.assertNotIn('pipeline/stages.json', source_scope.scope_files(stage), stage)
        for relative in ['pipeline/stages.json', 'pipeline/stage_resources.py', 'pipeline/adapters.py', 'pipeline/sensitivity_tasks.py',
                         'pipeline/layout_links.py']:
            self.assertNotIn(relative, source_scope.all_numerical_files(PACKAGE), relative)

    def test_changing_resources_keeps_every_numerical_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            copy = Path(tmp)/'replication'
            shutil.copytree(PACKAGE, copy, ignore=shutil.ignore_patterns('__pycache__', '_work'))
            before = {s: source_scope.numerical_source(s, copy)['sha256'] for s in GRAPH['stage_order']}
            infrastructure = source_scope.infrastructure_source(copy)['sha256']
            document = json.loads((copy/'pipeline/stages.json').read_text())
            for spec in document['stages'].values():
                spec['resources']['mem'] = '99G'
                spec['resources']['time'] = '99:00:00'
            (copy/'pipeline/stages.json').write_text(json.dumps(document, indent=2)+'\n')
            self.assertEqual(before, {s: source_scope.numerical_source(s, copy)['sha256'] for s in GRAPH['stage_order']})
            self.assertNotEqual(infrastructure, source_scope.infrastructure_source(copy)['sha256'])


class Relink(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        cls.old = cls.tmp/'old_release/replication'
        shutil.copytree(PACKAGE, cls.old, ignore=shutil.ignore_patterns('__pycache__', '_work'))

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, True)

    def setUp(self):
        self.root = Path(tempfile.mkdtemp(dir=self.tmp))
        self.layout = self.root/'work/research_layout'
        for name in ('results', 'paper'):
            (self.root/name).mkdir()
            (self.layout).mkdir(parents=True, exist_ok=True)
            (self.layout/name).symlink_to(self.root/name)
        mapping = json.loads((PACKAGE/'source_map.json').read_text())
        self.expected = {}
        for original, copied in mapping.items():
            if original.startswith(('code/', 'legacy/')):
                link = self.layout/original.rstrip('/')
                if link.exists() or link.is_symlink() or (link.parent.exists() and link.parent.is_symlink()):
                    continue
                link.parent.mkdir(parents=True, exist_ok=True)
                link.symlink_to(self.old/copied.rstrip('/'))
        self.links = layout_links._links(self.layout)

    def old_links(self):
        return [t for _, t in self.links if t.startswith(str(self.old))]

    def test_no_change_when_current(self):
        found = layout_links.plan(self.root, self.old)
        self.assertEqual((found['changes'], found['errors']), ([], []))
        self.assertGreater(found['current'], 300)

    def test_dry_plan_changes_nothing_and_apply_refreshes_every_link(self):
        found = layout_links.plan(self.root, PACKAGE)
        self.assertEqual(len(found['changes']), len(self.old_links()))
        self.assertEqual(found['errors'], [])
        self.assertEqual(found['old_roots'], [str(self.old)])
        self.assertEqual(layout_links._links(self.layout), self.links)
        journal = layout_links.apply(self.root, found, 'tester')
        self.assertTrue(Path(journal).is_file())
        self.assertEqual(layout_links.plan(self.root, PACKAGE)['changes'], [])
        for link, target in layout_links._links(self.layout):
            if link.name not in ('results', 'paper'):
                self.assertTrue(target.startswith(str(PACKAGE)), (link, target))
                self.assertTrue(link.exists())
        event = source_binding.read_log(self.root)['events'][-1]
        self.assertEqual((event['kind'], event['links_refreshed']), ('layout_relinked', len(found['changes'])))
        self.assertEqual((self.layout/'results').resolve(), (self.root/'results').resolve())

    def test_numerical_difference_refuses_and_lists_the_file(self):
        victim = self.old/'code/02_events/missing_v4/aggregate_v4.py'
        original = victim.read_bytes()
        self.addCleanup(victim.write_bytes, original)
        victim.write_bytes(original+b'\n# changed\n')
        found = layout_links.plan(self.root, PACKAGE)
        self.assertTrue(any('code/02_events/missing_v4/aggregate_v4.py' in e and 'differs' in e for e in found['errors']), found['errors'])
        self.assertIsNone(layout_links.apply(self.root, found))
        self.assertEqual(layout_links._links(self.layout), self.links)
        self.assertIn('Refusing', layout_links.refusal_message(found))

    def test_non_numerical_difference_is_allowed(self):
        numerical = source_scope.all_numerical_files(PACKAGE)
        extra = self.old/'code/02_events/missing_v4/NOTES.md'
        extra.write_text('x')
        self.addCleanup(extra.unlink)
        self.assertNotIn('code/02_events/missing_v4/NOTES.md', numerical)
        self.assertEqual(layout_links.plan(self.root, PACKAGE)['errors'], [])

    def test_missing_target_in_new_release_refuses(self):
        link = self.layout/'code/zz_old_only.py'
        link.symlink_to(self.old/'code/zz_old_only.py')
        mapping = PACKAGE/'source_map.json'
        document = json.loads(mapping.read_text())
        self.assertNotIn('code/zz_old_only.py', document)
        with tempfile.TemporaryDirectory() as tmp:
            new = Path(tmp)/'replication'
            shutil.copytree(PACKAGE, new, ignore=shutil.ignore_patterns('__pycache__', '_work'))
            document['code/zz_old_only.py'] = 'code/zz_old_only.py'
            (new/'source_map.json').write_text(json.dumps(document))
            found = layout_links.plan(self.root, new)
        self.assertTrue(any('target missing in this release' in e for e in found['errors']), found['errors'])

    def test_unreadable_old_release_uses_receipt_hashes(self):
        # Point every link at a path that no longer exists, as after the old checkout left the sandbox.
        for link, target in self.links:
            if target.startswith(str(self.old)):
                link.unlink()
                link.symlink_to(target.replace(str(self.old), str(self.tmp/'vanished/replication')))
        found = layout_links.plan(self.root, PACKAGE)
        self.assertEqual(found['errors'], [])
        self.assertTrue(found['unverified'], 'without receipts the numerical files are listed as unverified')
        receipts = self.root/'work/receipts'
        receipts.mkdir(parents=True)
        for number, stage in enumerate(['H4', 'C', 'T']):
            record = dict(stage=stage, status='succeeded', numerical_source=source_scope.numerical_source(stage, PACKAGE))
            (receipts/f'{stage}.0.{number}.json').write_text(json.dumps(record))
        recorded = layout_links.plan(self.root, PACKAGE)
        self.assertEqual(recorded['errors'], [])
        self.assertLess(len(recorded['unverified']), len(found['unverified']))
        record = json.loads((receipts/'H4.0.0.json').read_text())
        victim = 'code/02_events/missing_v4/aggregate_v4.py'
        record['numerical_source']['files'][victim] = '0'*64
        (receipts/'H4.0.0.json').write_text(json.dumps(record))
        # another receipt of the same stage with the right hash would also be accepted; make all of them wrong
        for path in receipts.glob('*.json'):
            data = json.loads(path.read_text())
            if victim in data['numerical_source']['files']:
                data['numerical_source']['files'][victim] = '0'*64
                path.write_text(json.dumps(data))
        bad = layout_links.plan(self.root, PACKAGE)
        self.assertTrue(any(victim in e for e in bad['errors']), bad['errors'])


class LauncherResume(Base):
    def test_resume_refreshes_links_dry_run_does_not(self):
        self.launch({}, only='init')
        layout = self.root/'work/research_layout'
        layout.mkdir(parents=True, exist_ok=True)
        old = Path(self.tmp)/'old/replication'
        shutil.copytree(PACKAGE, old, ignore=shutil.ignore_patterns('__pycache__', '_work', 'tests'))
        link = layout/'code/missing_v4/aggregate_v4.py'
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(old/'code/02_events/missing_v4/aggregate_v4.py')
        self.assertTrue(link.exists())
        shutil.rmtree(old.parent)  # the old checkout is gone
        self.assertFalse(link.exists())
        error, _ = self.launch({}, only='init', dry=True, resume=True)
        self.assertIsNone(error)
        self.assertFalse(link.exists(), 'a dry run must not change links')
        error, _ = self.launch({}, only='init', resume=True)
        self.assertIsNone(error)
        self.assertTrue(link.exists())
        self.assertTrue(os.readlink(link).startswith(str(PACKAGE)))
        events = source_binding.read_log(self.root)['events']
        self.assertIn('layout_relinked', [e['kind'] for e in events])


if __name__ == '__main__':
    unittest.main()
