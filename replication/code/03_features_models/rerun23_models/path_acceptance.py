# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
from common import *
from final import finalbase
b=finalbase('final23_path_acceptance')
obj=json.loads((RESULT/'features_pruned.json').read_text())
lp=module('rrpath','code/lasso_v16/lpath.py',[("from common import *","from rrbase import *")]);lp.REPS={s:obj['rule_A'][s]['representatives'] for s in ['norm','bps']}
module('rrpathcheck','code/lasso_v16/acc_path.py',[("from lpath import *","from rrpath import *")])
df=pd.read_csv(RESULT/'tables/acceptance_path_recompute.csv');df.insert(0,'feature_set','final23');write_csv(df,RESULT/'tables/acceptance_path_recompute.csv',index=False)
module('rr1secheck','code/lasso_v16/acc_alpha1se.py',[("from lpath import","from rrpath import")])
assert df.pass_lt_1e6.all()
