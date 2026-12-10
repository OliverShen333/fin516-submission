"""One-month gate, called only after both pilot fits have completed."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
from pathlib import Path
import subprocess,sys
from safety import BASE,RESULT

def main():
    folder=BASE/'code/oos2026'
    for argv in [['acceptance.py','--months','2025-01'],['evaluate.py','--months','2025-01','--protocols','A'],['trading.py','--months','2025-01','--tag','pilot']]:
        subprocess.run([sys.executable,'-u',str(folder/argv[0])]+argv[1:],check=True)
    (RESULT/'pilot_passed.json').write_text('{"sample":"pseudo2025","month":"2025-01","passed":true}')
    print('PILOT_ALL_PASS',flush=True)

if __name__=='__main__':main()
