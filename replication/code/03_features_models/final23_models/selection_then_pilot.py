# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import subprocess,sys,os
subprocess.run([sys.executable,'freeze.py'],check=True)
env={**os.environ,'V17_TAG_PREFIX':'pilot_','V17_HS':'5'}
subprocess.run([sys.executable,'-u','fit_window.py','0'],env=env,check=True)
