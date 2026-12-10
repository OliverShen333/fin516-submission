"""Upstream merge reference: ../gross_cost_v19/merge.py (read-only).
D23 implementation is in merge.py; this marker performs no action.
"""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
