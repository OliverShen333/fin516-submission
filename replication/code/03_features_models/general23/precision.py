"""Float32 serialization parity, alongside the original strict result."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import numpy as np

def ordered(x):
    u=np.asarray(x,dtype='float32').view('uint32').astype('int64')
    return np.where(u & 0x80000000,0x80000000-(u & 0x7fffffff),0x80000000+u)

def precision(new,reference,reference64=None):
    new=np.asarray(new,dtype='float64');ref=np.asarray(reference,dtype='float32')
    assert np.isfinite(new).all() and np.isfinite(ref).all()
    dist=np.abs(ordered(new)-ordered(ref));err=float(np.max(np.abs(new.astype('float32').astype(float)-ref.astype(float)),initial=0))
    r=ref.astype(float) if reference64 is None else np.asarray(reference64,float)
    ae=np.abs(new-r);nz=r!=0
    pre=float(ae.max(initial=0))
    return dict(max_abs_diff=err,strict_passed=err<1e-9,max_ulp=int(dist.max(initial=0)),over_one_ulp_n=int((dist>1).sum()),ulp_passed=bool((dist<=1).all()),passed=pre<1e-9 if reference64 is not None else False,pre_serial_max_abs_diff=pre,pre_serial_max_rel_diff=float((ae[nz]/np.abs(r[nz])).max(initial=0)),reference_zero_n=int((~nz).sum()),pre_serial_reference='archived_coef_float64' if reference64 is not None else 'archived_float32')
