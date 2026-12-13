"""Test upstream-window completeness and containment without numerical work."""
from pathlib import Path
import tempfile
import unittest

from run_pipeline_window import input_paths, inventory


class WindowPreflight(unittest.TestCase):
    def test_window_requires_thirteen_months_and_all_lag_variants(self):
        months, paths = input_paths('2021-01')
        self.assertEqual(len(months), 13)
        self.assertEqual(months[0], '2020-01')
        self.assertEqual(months[-1], '2021-01')
        self.assertEqual(len(paths), 65)
        self.assertIn(Path('derived/signal_dataset_v1/lags_v3/2020-01.parquet'), paths)

    def test_missing_input_is_reported(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(FileNotFoundError, 'Incomplete data stage'):
                inventory(Path(directory), [Path('missing.parquet')])

    def test_link_outside_producer_root_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            source = base/'producer'
            source.mkdir()
            (base/'external').write_text('outside input')
            (source/'input').symlink_to(base/'external')
            with self.assertRaisesRegex(ValueError, 'outside supplied producer root'):
                inventory(source, [Path('input')])


if __name__ == '__main__':
    unittest.main()
