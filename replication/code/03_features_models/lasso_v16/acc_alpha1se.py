# Resolve all research inputs and outputs through the public configuration.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
"""Hand-worked check of alpha_1se rule. alphas descending: 1.0,.5,.25,.1,.05
mean CV err:           [10, 6, 5.0, 4.9, 5.5]; SE at min (alpha=.1) = 0.3 -> threshold 4.9+0.3=5.2
alphas with mean<=5.2: .25 (5.0), .1 (4.9)  -> largest = .25 ; alpha_min=.1. (.5 has 6>5.2 excluded)."""
import numpy as np
from lpath import pick_alphas
a=np.array([1,.5,.25,.1,.05]);m=np.array([10,6,5.0,4.9,5.5]);se=np.array([1,1,.5,.3,.4])
i_min,i_1se=pick_alphas(a,m,se);print('alpha_min',a[i_min],'alpha_1se',a[i_1se])
assert a[i_min]==.1 and a[i_1se]==.25
# tie rule: equal minima -> larger alpha
a2=np.array([1,.5,.25]);m2=np.array([3,2,2.]);se2=np.array([.1,.1,.1]);i,j=pick_alphas(a2,m2,se2);assert a2[i]==.5 and a2[j]==.5
print('HAND_EXAMPLE_PASS')
