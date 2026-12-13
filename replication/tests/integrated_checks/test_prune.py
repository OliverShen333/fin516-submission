"""Pruning must verify receipts and leave external smoke inputs untouched."""
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

SOURCE = Path(__file__).resolve().parents[2]/'pipeline/prune.py'
spec = importlib.util.spec_from_file_location('prune', SOURCE)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class PruneTests(unittest.TestCase):
    def test_verified_output_and_link(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)/'run'
            (root/'data').mkdir(parents=True)
            (root/'work/receipts').mkdir(parents=True)
            generated = root/'data/generated'
            generated.write_bytes(b'rebuilt')
            external = Path(directory)/'input'
            external.write_bytes(b'read only')
            (root/'data/input').symlink_to(external)
            outputs = {str(p.relative_to(root)): dict(bytes=p.stat().st_size,
                       sha256=hashlib.sha256(p.read_bytes()).hexdigest())
                       for p in [generated, root/'data/input']}
            (root/'work/receipts/comparison.0.0.json').write_text(json.dumps(
                dict(status='succeeded', outputs=outputs)))
            result = module.prune(root)
            self.assertEqual(result['bytes_reclaimed'], 7)
            self.assertFalse(generated.exists())
            self.assertEqual(external.read_bytes(), b'read only')
            self.assertTrue((root/'data/input').is_symlink())

    def test_requires_comparison(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(RuntimeError, 'final comparison'):
                module.prune(Path(directory))

    def test_changed_output_prevents_all_deletions(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root/'data').mkdir()
            (root/'work/receipts').mkdir(parents=True)
            files = [root/'data/a', root/'data/b']
            for path in files:
                path.write_bytes(b'original')
            outputs = {str(p.relative_to(root)): dict(bytes=8,
                       sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in files}
            (root/'work/receipts/comparison.0.0.json').write_text(json.dumps(
                dict(status='succeeded', outputs=outputs)))
            files[1].write_bytes(b'mutated!')
            with self.assertRaisesRegex(RuntimeError, 'changed since receipt'):
                module.prune(root)
            self.assertTrue(all(p.exists() for p in files))
            self.assertFalse((root/'work/prune.json').exists())


if __name__ == '__main__':
    unittest.main()
