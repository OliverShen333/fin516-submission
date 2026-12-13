"""Coverage, dependency barriers, provenance isolation and exclusive reducers."""
from collections import Counter
import hashlib
import importlib
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

P = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(P.parent), str(P), str(P/'pipeline')]
import adapters
import holdout
import trading_windows
from receipt_outputs import before_outputs, collect_outputs

owner = importlib.import_module('replication.code.04_trading.run_stage')
MONTHS = [f'{y}-{m:02d}' for y in range(2020, 2027) for m in range(1, 13) if (y, m) < (2026, 12)]


class PhaseTwo(unittest.TestCase):
    def test_graphs(self):
        for stage, sizes in [('T', [132, 80, 12, 1]), ('O', [1, 12, 1]),
                             ('replacement', [1, 60, 36, 1, 1, 60, 48, 1])]:
            tasks = adapters.records(stage, MONTHS, False)
            self.assertEqual([len(level) for level in adapters.levels(tasks)], sizes)
            self.assertEqual(len({t['id'] for t in tasks}), len(tasks))
            for level in adapters.levels(tasks):
                files = [p for t in level for p in t['outputs']]
                self.assertEqual(len(files), len(set(files)))
                if len(level) > 1:
                    self.assertFalse(any(t.get('capture_changes') for t in level))
            by_id = {t['id']: t for t in tasks}
            def ancestors(name):
                seen = set()
                pending = [name]
                while pending:
                    item = pending.pop()
                    if item not in seen:
                        seen.add(item)
                        pending.extend(by_id[item]['depends'])
                return seen
            self.assertEqual(ancestors(tasks[-1]['id']), set(by_id))

    def test_trading_inventory(self):
        with patch.dict(os.environ, SLURM_JOB_ID='test'), patch.object(Path, 'mkdir'), \
                patch.object(owner, 'call') as calls, patch.object(sys, 'argv', ['run_stage.py', 'trading']):
            owner.main()
            expected = Counter(map(str, calls.call_args_list))
            calls.reset_mock()
            for task in adapters.records('T', MONTHS, False):
                trading_windows.run(**task['payload'])
            self.assertEqual(expected, Counter(map(str, calls.call_args_list)))
            self.assertEqual(len(expected), calls.call_count)

    def test_holdout(self):
        tasks = adapters.records('O', MONTHS, False)
        with patch.object(owner, 'call') as calls:
            for task in tasks:
                holdout.run(**task['payload'])
        fits = [c.args for c in calls.call_args_list if c.args[0].endswith('/fit.py')]
        self.assertEqual(len(fits), 12)
        self.assertEqual([c[-1] for c in fits[:-1]], list(range(11)))
        self.assertEqual(len({c[c.index('--result')+1] for c in fits}), 12)
        self.assertTrue(all(c[c.index('--months')+1] == ','.join(MONTHS[-11:]) for c in fits))
        self.assertNotIn('--index', fits[-1])
        self.assertIn('B', fits[-1])
        self.assertEqual([Path(c.args[0]).stem for c in calls.call_args_list[-4:]],
                         ['finalize', 'evaluate', 'trading', 'finalize'])

    def test_replacement_preserves_every_step(self):
        commands = [c for t in adapters.records('replacement', MONTHS, False) for c in t['commands']]
        self.assertEqual([int(c[-1]) for c in commands], list(range(223)))

    def test_reducer_owns_only_changed_files(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root/'tables').mkdir()
            (root/'tables/old.csv').write_text('old')
            task = dict(capture_changes=True, outputs=['tables'])
            before = before_outputs(task, root.joinpath)
            (root/'tables/table.csv').write_text('new')
            (root/'tables/.pending.tmp').write_text('pending')
            files = collect_outputs(task, root, root.joinpath,
                                    lambda f: hashlib.sha256(f.read_bytes()).hexdigest(), before)
            self.assertEqual(list(files), ['tables/table.csv'])


class Formation(unittest.TestCase):
    def test_barriers_and_full_calendar(self):
        import formation
        plan = adapters.records('F', MONTHS, False)
        levels = adapters.levels(plan)
        self.assertEqual([len(g) for g in levels], [72, 1, 72, 1, 72, 1])
        for previous, level in zip(levels, levels[1:]):
            self.assertTrue(all(t['depends'] == [r['id'] for r in previous] for t in level))
        with patch.dict(os.environ, SLURM_JOB_ID='test'), patch.object(Path, 'rglob', return_value=[]), \
                patch.object(Path, 'rmdir'), patch.object(formation.uuid, 'uuid4') as fixed, \
                patch.object(formation.owner, 'command') as serial, patch.object(formation, 'command') as split, \
                patch.object(sys, 'argv', ['run_stage.py', '--stage', 'F', '--months', *MONTHS]):
            os.environ['FIN516_DATA_DIR'] = 'data'
            os.environ.pop('FIN516_TASK_JSON', None)
            fixed.return_value.hex = 'fixed'
            formation.owner.main()
            for task in plan:
                formation.run(**task['payload'])
            self.assertEqual(serial.call_args_list, split.call_args_list)

    def test_serial_records(self):
        import integrated_runner
        for stage in ('H4', 'H8', 'H9', 'C', 'F', 'T', 'O'):
            record = integrated_runner.serial_record(stage, MONTHS)
            self.assertEqual(record['id'], '0')
            if stage in ('T', 'O'):
                self.assertEqual(len(record['commands'][0][3:]), 60 if stage == 'T' else 11)
            else:
                self.assertEqual(len(record['payload']['months']), 83 if stage == 'F' else 60)
