"""Shared, versioned method settings for computation and ledger generation."""
import json
import os
from pathlib import Path

PATH = Path(os.environ.get('FIN516_PROTOCOL', Path(__file__).with_name('protocol.json')))
SETTINGS = json.loads(PATH.read_text())
TRAIN_WINDOW_MONTHS = SETTINGS['methods']['train_window_months']
PURGE_S = SETTINGS['methods']['purge_s']
BLOCK_DAYS_MONTH = SETTINGS['methods']['block_days_month']
# Changing a method requires a separately reviewed protocol revision.
if (TRAIN_WINDOW_MONTHS, PURGE_S, BLOCK_DAYS_MONTH) != (12, 3600, 3):
    raise ValueError('Unsupported protocol settings; numerical definitions must remain frozen')
