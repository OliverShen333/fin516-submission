"""Test command of writes below directories exactly as sensitivity.compute and ffill_entry do, without any mkdir."""
import os
import sys
from pathlib import Path

data = Path(os.environ['FIN516_DATA_DIR'])
targets = [data / 'derived/signal_dataset_v1/wf_v32_sensitivity/events.parquet',
           data / 'derived/ffill_entry_20261208/cache/dev_2021-01.parquet',
           data / 'ratio_robust_20261206/parts/pilot_done.json']
for path in targets:
    path.write_text('{}\n')
