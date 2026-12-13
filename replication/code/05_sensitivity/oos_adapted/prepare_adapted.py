# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import runpy
import sys
sys.path.insert(0, str(_fin_package/'code/03_features_models/oos2026'))
if __name__ == '__main__':
    runpy.run_path(str(_fin_package/'code/03_features_models/oos2026/prepare.py'), run_name='__main__')
