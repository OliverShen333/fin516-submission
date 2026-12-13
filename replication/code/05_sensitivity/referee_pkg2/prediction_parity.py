"""Float32 prediction rule of comparison_tolerances.json; analytic rules unchanged.

The one-ULP allowance or 1e-9 absolute floor applies only to float32 predictions from matched fits.
IDs, actual outcomes, coefficients, float64 analytics, and printed metrics keep
their separate strict checks. Absolute 2.4e-7 is not a blanket near-zero floor.
"""
import numpy as np

POLICY='float32_locked_fit_predictions_reference_ulp_or_analytic_floor'
ATOL=1e-9
RTOL=1e-8


def ordered_float32(values):
    bits=np.asarray(values,dtype=np.float32).view(np.uint32).astype(np.int64)
    magnitude=bits & 0x7fffffff
    return np.where(bits & 0x80000000,0x80000000-magnitude,0x80000000+magnitude)


def reference_ulp32(values):
    reference=np.abs(np.asarray(values,dtype=np.float32))
    bits=np.where(np.isfinite(reference),reference,0.).astype(np.float32).view(np.uint32)
    neighbor_bits=np.where(bits==0x7f7fffff,bits-1,bits+1).astype(np.uint32)
    return np.abs(neighbor_bits.view(np.float32).astype(np.float64)-reference.astype(np.float64))


def compare_prediction(actual,reference):
    a=np.asarray(actual);b=np.asarray(reference)
    if a.shape!=b.shape:raise ValueError('Prediction shapes differ')
    finite=np.isfinite(a)&np.isfinite(b)
    with np.errstate(invalid='ignore'):
        error=np.abs(a.astype(np.float64)-b.astype(np.float64))
    analytic=finite & np.isclose(a,b,atol=ATOL,rtol=RTOL)
    is_float32=a.dtype==np.dtype('float32') and b.dtype==np.dtype('float32')
    equal=finite & (a==b)
    if is_float32:
        distances=np.abs(ordered_float32(a)-ordered_float32(b))
        ulp=finite & (error<=reference_ulp32(b))
        floor=finite & (error<=ATOL)
        allowed=ulp|floor
        floor_only=floor&~ulp
        ulp_only_values=ulp&~floor
        max_ulp=int(distances[finite].max(initial=0))
        over_one=int((finite&(distances>1)).sum())
    else:
        allowed=analytic
        max_ulp=None
        over_one=None
        floor=np.zeros(a.shape,dtype=bool)
        floor_only=floor
        ulp_only_values=floor
    passed=bool(allowed.all())
    exact=bool(equal.all())
    floor_pass=passed and is_float32 and bool(floor_only.any())
    ulp_only=passed and is_float32 and not bool((finite&(error<=ATOL)).all()) and not floor_pass
    status='exact' if exact else 'mixed ULP/floor pass' if floor_pass and ulp_only_values.any() else 'absolute-floor pass' if floor_pass else 'ULP-only pass' if ulp_only else 'pass' if passed else 'FAIL'
    return dict(policy=POLICY if is_float32 else 'analytic_atol1e-9_rtol1e-8',
                dtype=str(a.dtype),reference_dtype=str(b.dtype),n=int(a.size),
                finite=bool(finite.all()),exact=exact,max_abs_error=float(error[finite].max(initial=0)),
                max_float32_ulp=max_ulp,changed_values=int((~equal).sum()),
                over_one_ulp_values=over_one,
                analytic_pass=bool(analytic.all()),legacy_abs1e9_pass=bool((finite&(error<=ATOL)).all()),
                ulp_only_pass=ulp_only,ulp_only_values=int(ulp_only_values.sum()),
                absolute_floor_pass=floor_pass,
                absolute_floor_values=int((floor&~equal).sum()),
                floor_only_values=int(floor_only.sum()),
                status=status,
                passed=passed)
