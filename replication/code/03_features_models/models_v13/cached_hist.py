# Resolve all research inputs and outputs through the public configuration.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
"""Reuse identical training bins between warm-start checkpoints; no estimator change."""
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
class CachedHistGradientBoostingRegressor(HistGradientBoostingRegressor):
 def _bin_data(self,X,is_training_data):
  if is_training_data and hasattr(self,'_v13_train_bins'):
   assert X.shape==self._v13_train_X.shape and np.array_equal(X,self._v13_train_X),'warm-start training data must be identical'
   self._bin_mapper=self._v13_mapper
   return self._v13_train_bins
  binned=super()._bin_data(X,is_training_data)
  if is_training_data:self._v13_train_X=X;self._v13_train_bins=binned;self._v13_mapper=self._bin_mapper
  return binned
