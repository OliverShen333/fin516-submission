"""Compatibility entry point for the synchronous shared-launcher adapter.

Run inside Slurm; forwards --months and --smoke to run_stage.py.
"""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import runpy
import sys
_adapter = _fin_package/'code/04_trading/run_stage.py'
if __name__ == '__main__':
    sys.argv = [str(_adapter), 'oos-core', *sys.argv[1:]]
    runpy.run_path(str(_adapter),run_name='__main__')
