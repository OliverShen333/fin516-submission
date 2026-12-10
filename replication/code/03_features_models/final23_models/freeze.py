# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
from common import *
arch={}
for scale in ['norm','bps']:
 d=pd.read_csv(OUT/'selection'/f'arch_{scale}.csv');r=d[d.selected].iloc[0]
 arch[scale]=dict(hidden=list(map(int,r.hidden.split('-'))),dropout=float(r.dropout),weight_decay=float(r.weight_decay),val_mse=float(r.val_mse))
write_json(RESULT/'architecture_frozen.json',arch)
print(arch)
