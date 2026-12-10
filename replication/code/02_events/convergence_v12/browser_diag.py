# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import subprocess,shutil,os
binary=_fin_config.resolve('data', 'derived/convergence_v12_browser/firefox/firefox')
print('hostname',os.uname().nodename,'firefox',shutil.which('firefox'),'runtime',binary,flush=True)
for cmd in [[binary,'--headless','--version'],[binary,'--headless','--no-remote','--screenshot','/tmp/v12-browser-diagnostic.png','about:blank']]:
 try:
  r=subprocess.run(cmd,capture_output=True,text=True,timeout=20);print(r.returncode,r.stdout,r.stderr,flush=True)
 except Exception as e:print(repr(e),flush=True)
