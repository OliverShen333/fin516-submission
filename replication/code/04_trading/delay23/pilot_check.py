# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import gate
import aggregate
import shutil
from pathlib import Path
aggregate.main(7,True)
aggregate.main(10,True)
out=gate.OUT
for source,dest in [(out/'pilot/2021-01.parquet',out/'monthly/2021-01.parquet'),(out/'checks/pilot_2021-01_fit.json',out/'checks/2021-01_fit.json'),(out/'checks/pilot_2021-01_trials.csv',out/'checks/2021-01_trials.csv'),(out/'timing/pilot_2021-01.json',out/'timing/2021-01.json')]:
 assert not dest.exists();shutil.copy2(source,dest)
print('PILOT_PASS promoted exact January outputs without refitting',flush=True)
