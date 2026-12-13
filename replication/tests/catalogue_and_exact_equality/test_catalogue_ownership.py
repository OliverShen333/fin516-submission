"""exactly one stage writes results/catalogue_summary.json.

E_catalogue owns the file and its receipt. DS writes the completed funnel check to its own path.
The launcher's receipt-output guard is unchanged.
"""
import ast
import json
import re
import sys
import unittest
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PACKAGE / 'pipeline'))


class Ownership(unittest.TestCase):
    def setUp(self):
        self.stages = json.loads((PACKAGE / 'pipeline/stages.json').read_text())['stages']

    def test_one_stage_declares_the_summary(self):
        owners = [name for name, spec in self.stages.items() if 'results/catalogue_summary.json' in spec.get('parents', [])]
        self.assertEqual(owners, ['E_catalogue'])
        funnel = [name for name, spec in self.stages.items() if 'results/catalogue_funnel_check.json' in spec.get('parents', [])]
        self.assertEqual(funnel, ['DS'])

    def test_ledger_reads_the_e_catalogue_file(self):
        inputs = json.loads((PACKAGE / 'pipeline/ledger_inputs.json').read_text())['inputs']
        owners = {row['source']: row['stage'] for row in inputs}
        self.assertEqual(owners['catalogue_summary.json'], 'E_catalogue')

    def test_only_publish_writes_the_summary(self):
        tree = ast.parse((PACKAGE / 'code/01_data/catalogue_summary.py').read_text())
        writers = {}
        for function in [n for n in tree.body if isinstance(n, ast.FunctionDef)]:
            writers[function.name] = [ast.get_source_segment((PACKAGE / 'code/01_data/catalogue_summary.py').read_text(), c)
                                      for c in ast.walk(function) if isinstance(c, ast.Call) and getattr(c.func, 'id', '') == 'text']
        self.assertTrue(all('catalogue_funnel_check.json' in w and "'catalogue_summary.json'" not in w for w in writers['crosscheck_funnel']))
        self.assertTrue(writers['publish'])

    def test_no_other_script_writes_the_summary(self):
        found = []
        for path in PACKAGE.rglob('*.py'):
            if 'tests' in path.relative_to(PACKAGE).parts or path.name == 'catalogue_summary.py':
                continue
            text = path.read_text()
            if re.search(r"catalogue_summary\.json'\s*,\s*encoded|/\s*'catalogue_summary\.json'\)\s*\.write", text):
                found.append(str(path.relative_to(PACKAGE)))
        self.assertEqual(found, [])

    def test_receipt_output_guard_is_not_weakened(self):
        source = (PACKAGE / 'pipeline/integrated_runner.py').read_text()
        self.assertEqual(source.count("raise RuntimeError('Receipt output changed; use a fresh run root: '+rel)"), 2)
        self.assertIn("path.stat().st_size not in {e['bytes'] for e in stage_versions(node.split('.')[0]).get(rel, [])}", source)


if __name__ == '__main__':
    unittest.main()
