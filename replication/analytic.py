"""Parity checks for deterministic numeric results within a run."""
import numpy as np
import pandas as pd


def close(old, new, *, atol=1e-9, rtol=1e-8, exact=False, column='', equal_nan=True):
    """Apply PLAN section 5 per cell: |new-old| <= atol + rtol*max(|old|, |new|).

    Retain larger stage allowances. Integer pairs, counts and IDs are exact,
    including when a table stores counts as floats. Missing positions must
    agree; infinities must agree in sign. Never compare reduced errors.
    """
    a, b = np.asarray(old), np.asarray(new)
    if a.shape != b.shape:
        raise ValueError(f'Parity shape mismatch: {a.shape} != {b.shape}')
    name = str(column).lower()
    exact = (exact or name in {'n', 'count', 'id', 'months_positive', 'pos_months', 'seed', 'reps'}
             or name.startswith(('n_', 'count_')) or name.endswith(('_n', '_id', '_count')))
    if a.dtype.kind in 'biu' or b.dtype.kind in 'biu':
        if a.dtype.kind in 'biu' and b.dtype.kind in 'biu' and np.result_type(a,b).kind != 'f':
            return np.equal(a, b)
        exact = True
    if a.dtype.kind not in 'biuf' or b.dtype.kind not in 'biuf':
        ma, mb = pd.isna(a), pd.isna(b)
        return (equal_nan & ma & mb) | (~ma & ~mb & np.equal(
            np.where(ma, None, a), np.where(mb, None, b)))
    same = (a == b) | (equal_nan & np.isnan(a) & np.isnan(b))
    if exact:
        if a.dtype.kind in 'biu' or b.dtype.kind in 'biu':
            return np.equal(a.astype(object), b.astype(object))
        return same
    a, b = a.astype(float, copy=False), b.astype(float, copy=False)
    with np.errstate(invalid='ignore', over='ignore'):
        band = atol + rtol*np.maximum(abs(a), abs(b))
        return same | (np.isfinite(a) & np.isfinite(b) & (abs(a-b) <= band))


def matches(old, new, **options):
    """Return a JSON-safe verdict for a scalar or a complete array."""
    return bool(np.all(close(old, new, **options)))
