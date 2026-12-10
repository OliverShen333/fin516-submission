"""Use a released slot for still-distant November fits; original shards skip cached results."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import os
from trees import main
assert os.environ.get('SLURM_JOB_ID')
main('2026-11','norm','cs')
main('2026-11','norm','cp')
