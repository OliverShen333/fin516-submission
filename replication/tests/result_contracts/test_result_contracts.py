from pathlib import Path
import sys
import unittest
from unittest.mock import patch

P = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(P/'pipeline'))
import result_contracts as contracts


class ResultGraph(unittest.TestCase):
    maxDiff = None
    def test_producers(self):
        errors = []
        contracts.check(errors)
        self.assertEqual(errors, [])

    def test_post_reduction_owns_updated_manifests(self):
        import json
        months = [f'2026-{m:02}' for m in range(1, 12)]
        task = contracts.records('O', months, False)[-1]
        tables = 'results/2026-12-06_oos2026_run/tables'
        self.assertNotIn(tables, task['outputs'])
        self.assertNotIn(tables+'/input_manifest.csv', task['outputs'])
        self.assertIn(tables+'/trading_drill.csv', task['outputs'])
        self.assertIn(tables+'/paired_metrics_2026-01_2026-11.csv', task['outputs'])
        graph = json.loads((P/'pipeline/stages.json').read_text())['stages']
        self.assertIn(tables+'/input_manifest.csv', graph['O_post']['parents'])

    def test_new_reader_requires_writer(self):
        errors = []
        with patch.object(contracts, 'readers', return_value={'2026-12-08_example/tables/missing.csv'}):
            contracts.check(errors)
        self.assertTrue(any('missing.csv' in e for e in errors))

    def test_unscheduled_merge_fails(self):
        original = contracts.records

        def omit_merge(*args):
            tasks = original(*args)
            for task in tasks:
                task['commands'] = [c for c in task['commands'] if not
                                    (c[0].endswith('driver_tables.py') and c[1:] == ['merge'])]
            return tasks

        errors = []
        with patch.object(contracts, 'records', omit_merge):
            contracts.check(errors)
        self.assertTrue(any('before A' in e for e in errors))


if __name__ == '__main__':
    unittest.main()
