"""Exercise interrupted serialization and rejection of escaped output paths in Slurm."""
import os
from pathlib import Path
import sys
import unittest

PACKAGE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PACKAGE))
sys.path.insert(0, str(PACKAGE.parent))
import config
from replication.code.driver_v8.atomic import atomic_csv


@unittest.skipUnless(os.environ.get('SLURM_JOB_ID'), 'Run with Slurm and isolated configured roots')
class Atomic(unittest.TestCase):
    def test_failed_serialization_preserves_previous_output(self):
        target = Path(config.WORK_DIR) / 'atomic-test.csv'
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text('previous\n')
        class Interrupted:
            def to_csv(self, path):
                Path(path).write_text('partial\n')
                raise RuntimeError('simulated interrupted serializer')
        with self.assertRaises(RuntimeError):
            atomic_csv(Interrupted(), target)
        self.assertEqual(target.read_text(), 'previous\n')
        self.assertEqual(list(target.parent.glob('.atomic-test-*')), [])
        target.unlink()

    def test_output_outside_run_is_rejected(self):
        with self.assertRaises(ValueError):
            atomic_csv(None, PACKAGE / 'forbidden.csv')


if __name__ == '__main__':
    unittest.main()
