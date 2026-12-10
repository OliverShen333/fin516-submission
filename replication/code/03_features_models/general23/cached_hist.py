"""Reuse identical training bins between warm-start checkpoints; no estimator change."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
class CachedHistGradientBoostingRegressor(HistGradientBoostingRegressor):
 def _raw_predict(self,X,n_threads=None):
  # Warm starts revisit the same binned training matrix. Add only the new
  # predictors, in exactly sklearn's original summation order.
  if getattr(self,'_in_fit',False) and hasattr(self,'_v13_train_bins') and X is self._v13_train_bins:
   count=getattr(self,'_cached_raw_count',0)
   if count<=len(self._predictors) and hasattr(self,'_cached_raw'):
    raw=self._cached_raw.copy(order='F')
   else:
    raw=np.zeros((len(X),self.n_trees_per_iteration_),dtype=self._baseline_prediction.dtype,order='F');raw+=self._baseline_prediction;count=0
   self._predict_iterations(X,self._predictors[count:],raw,True,n_threads or 4)
   self._cached_raw=raw.copy(order='F');self._cached_raw_count=len(self._predictors)
   return raw
  return super()._raw_predict(X,n_threads)
 def _bin_data(self,X,is_training_data):
  if is_training_data and hasattr(self,'_v13_train_bins'):
   assert X.shape==self._v13_train_X.shape and np.array_equal(X,self._v13_train_X,equal_nan=True),'warm-start training data must be identical'
   self._bin_mapper=self._v13_mapper
   return self._v13_train_bins
  binned=super()._bin_data(X,is_training_data)
  if is_training_data:self._v13_train_X=X;self._v13_train_bins=binned;self._v13_mapper=self._bin_mapper
  return binned
