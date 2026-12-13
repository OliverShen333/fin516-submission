"""Exercise the shipped source locks without a run directory or holdout token."""
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


P = Path(__file__).resolve().parents[2]
OOS = Path('code/03_features_models/oos2026')


class FrozenSources(unittest.TestCase):
    def test_rerun(self):
        # Use a fresh interpreter so cached config and protocol modules cannot
        # point the validator back to another checkout.
        env = {k: v for k, v in os.environ.items() if not k.startswith('FIN516_')}
        with tempfile.TemporaryDirectory() as tmp:
            package = Path(tmp) / 'replication'
            spec = OOS / 'frozen_spec.json'
            hashes = json.loads((P / spec).read_text())['sha256']
            self.assertEqual(len(hashes), 14)
            for relative in [spec, 'config.py', *hashes]:
                self.assertIn(P, (P / relative).resolve().parents)
                target = package / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(P / relative, target)
            for sample, month in [('pseudo2025', '2025-01'), ('oos2026', '2026-01')]:
                with self.subTest(sample=sample):
                    result = subprocess.run([
                        sys.executable, '-I', '-B', '-c',
                        'import sys; sys.path.insert(0, sys.argv[1]); import safety; '
                        'safety.validate(sys.argv[2], [sys.argv[3]], mode="rerun")',
                        str(package / OOS), sample, month,
                    ], cwd=package, env=env, capture_output=True, text=True)
                    self.assertEqual(result.returncode, 0, result.stderr)
            # Load the validator before perturbing even its own source and
            # protocol. Every entry must still be enforced independently.
            result = subprocess.run([sys.executable, '-I', '-B', '-c', '''
import sys
sys.path.insert(0, sys.argv[1])
import safety
spec = safety.frozen_spec()
for relative in spec['sha256']:
    path = safety._fin_package / relative
    original = path.read_bytes()
    path.write_bytes(original + b'\\n')
    try:
        safety.validate('oos2026', ['2026-01'], mode='rerun')
    except ValueError as exc:
        if str(exc) != 'DENIED: frozen specification hash mismatch: ' + relative:
            raise
    else:
        raise AssertionError(relative)
    finally:
        path.write_bytes(original)
''', str(package / OOS)], cwd=package, env=env, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_paper_and_policy(self):
        for manifest in ['manifest_sources.json', 'pipeline/numeric_literal_classification.json']:
            for name, expected in json.loads((P / manifest).read_text())['source_sha256'].items():
                self.check_digest(P / 'paper' / name, expected)
        for name, expected in json.loads((P / 'paper_source_reference.json').read_text()).items():
            self.check_digest(P / name, expected)
        assets = P / 'code/06_paper_assets'
        policy = json.loads((assets / 'comparison_tolerances_v4.json').read_text())
        self.check_digest(assets / policy['extends'], policy['extends_sha256'])

    def check_digest(self, path, expected):
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), expected, str(path))

    def test_numeric_strings(self):
        for entry in json.loads((P / 'numeric_reconciliation.json').read_text()):
            with (P / entry['copy']).open(encoding='utf-8-sig', newline='') as stream:
                rows = ('\x1f'.join(row[c] for c in entry['numeric_columns'])
                        for row in csv.DictReader(stream))
                digest = hashlib.sha256('\n'.join(rows).encode()).hexdigest()
            self.assertEqual(digest, entry['numeric_sha256'], entry['copy'])


if __name__ == '__main__':
    unittest.main()
