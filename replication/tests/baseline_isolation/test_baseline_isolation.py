"""Regression tests for production source and baseline isolation."""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

PACKAGE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PACKAGE))
sys.path.insert(0, str(PACKAGE / 'pipeline'))

from compare_results import compare
import baseline_isolation
import path_preflight
import source_scope


class IsolationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.analysis = path_preflight.analyse(PACKAGE, expand=True, package_paths=True)

    def test_full_production_plan(self):
        stages = {task['stage'] for task in self.analysis['plan']}
        self.assertEqual(stages, set(self.analysis['graph']['stages']))
        self.assertEqual(baseline_isolation.check(PACKAGE, self.analysis), [])

    def test_old_ledger_scope_and_self_output_are_rejected(self):
        document = source_scope.scopes(PACKAGE)
        document['stages']['L'] = ['ledger_numeric_reference.json', 'paper', 'results/ledger']
        with patch.object(source_scope, 'scopes', return_value=document):
            errors = baseline_isolation.check(PACKAGE, self.analysis)
        self.assertIn('L: numerical scope includes denied baseline replication/ledger_numeric_reference.json', errors)
        self.assertIn('L: numerical scope includes denied baseline replication/paper/ledger_ci_macros.tex', errors)
        self.assertIn('L: numerical scope includes its own output results/ledger', errors)

    def test_command_reads_and_package_writes(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / 'replication'
            root.mkdir()
            (root / 'source_map.json').write_text('{}')
            (root / 'probe.py').write_text(
                "from pathlib import Path\n"
                "package = Path(__file__).resolve().parent\n"
                "(package / 'ledger_numeric_reference.json').read_bytes()\n"
                "with open(package.parent / 'paper/build/main.pdf', 'rb') as stream:\n"
                "    stream.read()\n"
                "(package / 'probe.py').write_text('generated')\n"
            )
            operations = path_preflight.scan_script(path_preflight.Scanner(root, package_paths=True), 'probe.py')
        tasks = [dict(stage='L', parents=[]), dict(stage='comparison', parents=[])]
        analysis = dict(graph={'stages': {'L': {}, 'comparison': {}}}, plan=tasks,
                        scripts_of=lambda task: ('probe.py',), script_ops={'probe.py': operations})
        document = source_scope.scopes(PACKAGE)
        document['stages']['L'] = ['probe.py']
        with patch.object(source_scope, 'scopes', return_value=document):
            errors = baseline_isolation.check(PACKAGE, analysis)
        self.assertIn('L: probe.py:3 reads denied baseline replication/ledger_numeric_reference.json', errors)
        self.assertIn('L: probe.py:4 reads denied baseline paper/build/main.pdf', errors)
        self.assertIn('L: numerical scope includes its own output probe.py', errors)
        self.assertIn('comparison: probe.py:3 reads denied baseline replication/ledger_numeric_reference.json', errors)
        self.assertFalse(any(error.startswith('comparison:') and 'main.pdf' in error for error in errors))

    def test_scope_comparison_exception_is_only_for_stored_results(self):
        document = source_scope.scopes(PACKAGE)
        document['stages']['comparison'].append('paper/tables')
        with patch.object(source_scope, 'scopes', return_value=document):
            errors = baseline_isolation.check(PACKAGE, self.analysis)
        self.assertIn('comparison: numerical scope includes denied baseline replication/paper/tables', errors)
        self.assertFalse(any('scope includes denied baseline replication/stored_results' in error for error in errors))

    def test_source_map_target_in_a_denied_directory_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            package = root / 'replication'
            package.mkdir()
            (package / 'source_map.json').write_text(json.dumps({'code/x.py': 'stored_results/x.py'}))
            analysis = dict(graph={'stages': {}}, plan=[], scripts_of=lambda task: (), script_ops={})
            with patch.object(source_scope, 'scopes', return_value=dict(shared=[], stages={}, dispatchers={})):
                errors = baseline_isolation.check(package, analysis)
        self.assertEqual(errors, ['source_map entry code/x.py links denied baseline replication/stored_results/x.py'])

    def test_deployed_policy(self):
        checker = os.environ.get('FIN516_ACCEPTANCE_POLICY')
        if not checker:
            self.skipTest('Set FIN516_ACCEPTANCE_POLICY to the deployed path checker.')
        self.assertEqual(baseline_isolation.policy_errors(checker), [])


class InventoryTests(unittest.TestCase):
    def test_production_grades_reference_files_and_records_extra_outputs(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            ref, new = root / 'ref', root / 'new'
            ref.mkdir()
            new.mkdir()
            for directory in [ref, new]:
                (directory / 'known.csv').write_text('id,value\na,1\n')
            (new / 'new_output.json').write_text('{"new": true}')
            self.assertEqual(compare(ref, new, root / 'symmetric'), 1)
            self.assertEqual(compare(ref, new, root / 'comparison', reference_inventory=True), 0)
            result = json.loads((root / 'comparison/comparison.json').read_text())
            self.assertEqual(result['unreferenced_generated_files'], ['new_output.json'])
            self.assertEqual(result['summary']['primary_policy'], 'v3')
            self.assertEqual(result['summary']['policies']['v4']['role'], 'second verdict')
            (new / 'known.csv').unlink()
            self.assertEqual(compare(ref, new, root / 'missing', reference_inventory=True), 1)
            (ref / 'known.csv').unlink()
            with self.assertRaisesRegex(ValueError, 'no comparable files'):
                compare(ref, new, root / 'empty', reference_inventory=True)


if __name__ == '__main__':
    unittest.main()
