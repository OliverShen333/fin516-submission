"""Re-evaluate comparison flags, treating empty-cell NA==NA as agreement."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
from common_ref import *
assert_job()
p=WORK/'parts/C_grid_reconciliation.csv'
d=pd.read_csv(p)
d['passed']=(d.n_error==0)&((d.mean_g_error.abs()<1e-9)|(d.mean_g.isna()&d.mean_g_reference.isna()))
d.to_csv(p,index=False)  # repair our own derived acceptance flags only
assert d.passed.all()
print('C_RECONCILIATION',len(d),'empty_cells',int(d.mean_g.isna().sum()),flush=True)
