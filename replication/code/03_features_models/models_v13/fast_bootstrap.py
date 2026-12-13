# Resolve all research inputs and outputs through the public configuration.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
"""Identical moving-block draws, summed with cached day multiplicities."""
from functools import lru_cache
import numpy as np

@lru_cache(maxsize=6)
def draw_weights(n,h,block):
 rng=np.random.default_rng(20261203+10*h);b=min(block,n);nb=(n+b-1)//b
 weights=np.zeros((9999,n),dtype=np.float64)
 for k in range(0,9999,128):
  size=min(128,9999-k)
  starts=rng.integers(0,n-b+1,size=(size,nb))
  idx=(starts[:,:,None]+np.arange(b)).reshape(size,-1)[:,:n]
  np.add.at(weights[k:k+size],(np.arange(size)[:,None],idx),1.)
 assert np.array_equal(weights.sum(1),np.full(9999,n))
 weights.flags.writeable=False
 return weights

def weighted_bootstrap(a,h,block):
 weights=draw_weights(len(a),h,block)
 for k in range(0,9999,128):yield weights[k:k+128]@a
