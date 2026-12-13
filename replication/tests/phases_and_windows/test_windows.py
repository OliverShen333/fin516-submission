"""Check the full calendar against the singleton command inventory."""
import collections
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

P = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(P.parent), str(P/'pipeline')]
import adapters
import historical
from replication.code.driver_v8 import pipeline as original


class WindowTests(unittest.TestCase):
    def test_full_calendar(self):
        for stage, sizes in [('H4', [60, 1]), ('H8', [60]), ('H9', [63]), ('C', [144, 27, 1])]:
            rows = adapters.records(stage, original.MONTHS, False)
            levels = adapters.levels(rows)
            self.assertEqual([len(level) for level in levels], sizes)
            self.assertEqual(len(set(t['id'] for t in rows)), len(rows))
            if stage in ('C', 'H4'):
                self.assertEqual(set(rows[-1]['depends']), {t['id'] for t in rows[:-1]})
            owned = set()
            for task in rows:
                for directory in task['outputs']:
                    token = directory, task['payload'].get('month')
                    self.assertNotIn(token, owned)
                    owned.add(token)
            with patch.dict(os.environ, SLURM_JOB_ID='test'), patch.object(Path, 'is_file', return_value=True), \
                    patch.object(Path, 'mkdir'), patch('shutil.copyfile'), \
                    patch.object(original, 'command') as serial, patch.object(historical, 'command') as split:
                original.run(stage, original.MONTHS[12:])
                for row in rows:
                    p = row['payload']
                    historical.run(stage, p['months'], p['smoke'], p['phase'], p['key'])
                def inventory(calls):
                    return collections.Counter(map(str, calls.call_args_list))
                self.assertEqual(inventory(serial), inventory(split), stage)
                self.assertEqual(len(inventory(split)), split.call_count)

    def test_separate_compute_logs(self):
        rows = adapters.records("C", original.MONTHS, False)
        scripts = {r["payload"]["phase"]: r["commands"][0][0] for r in rows}
        self.assertNotEqual(scripts["window"], scripts["convergence"])
        self.assertNotEqual(scripts["ic"], scripts["period"])

    def test_smoke(self):
        for stage, count in [('H4', 2), ('H8', 1), ('H9', 1), ('C', 15)]:
            self.assertEqual(len(adapters.records(stage, original.MONTHS[:13], True)), count)


sys.path.insert(0, str(P/'tests/launcher_concurrency'))
import test_launcher_concurrency as launcher
import json


class RestartTests(launcher.Base):
    def test_cancelled_singleton_can_be_replanned_only_on_explicit_rerun(self):
        work = self.root/'work'
        work.mkdir(parents=True)
        index = work/'job_index.json'
        index.write_text(json.dumps({'H4.0': dict(job_id='500', tasks=1, chunk=32)}))
        tasks = {'H4': launcher.independent(60)}
        error, _ = self.launch(tasks, only='H4', resume=True, dry=True)
        self.assertIn('Recorded chunking', error)
        error, rows = self.launch(tasks, ['--rerun-stages', 'H4'], only='H4', resume=True, dry=True)
        self.assertIsNone(error)
        self.assertEqual([r['tasks'] for r in rows], [32, 28])
        self.set_job('500', 'PENDING')
        error, _ = self.launch(tasks, ['--rerun-stages', 'H4'], only='H4', resume=True, dry=True)
        self.assertIn('active jobs', error)
