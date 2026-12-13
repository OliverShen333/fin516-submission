"""Independent formula and empty-root checks. Run inside the locked Slurm job."""
import importlib.util
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd


def main():
    package = Path(__file__).resolve().parents[2]
    directory = package / 'code/03_features_models/final23_models'
    sys.path.insert(0, str(directory))
    import common as c
    from evaluate import moments, metrics
    assert (c.OUT / 'checks').is_dir()
    c.write_json(c.OUT / 'checks/nested/empty_root.json', {'created': True})
    frame=pd.DataFrame({'event_id':[1,2],'value':[.1,.2]})
    destination=c.OUT/'checks/nested/atomic.parquet'
    c.write_parquet(frame,destination,index=False)
    pd.testing.assert_frame_equal(pd.read_parquet(destination),frame)
    try:
        c.write_parquet(frame.assign(value=0),destination,index=False)
    except FileExistsError:
        pass
    else:
        raise AssertionError('atomic publication overwrote an existing prediction')
    pd.testing.assert_frame_equal(pd.read_parquet(destination),frame)
    assert not list(destination.parent.glob('*.partial'))
    csvpath=c.OUT/'checks/nested/atomic.csv'
    c.write_csv(frame,csvpath,index=False)
    pd.testing.assert_frame_equal(pd.read_csv(csvpath),frame)
    zpath=c.OUT/'checks/nested/atomic.npz'
    c.write_npz(zpath,values=frame.value.to_numpy())
    np.testing.assert_array_equal(np.load(zpath)['values'],frame.value.to_numpy())
    n = 137
    rng = np.random.default_rng(6)
    y = rng.normal(size=n)
    x = y * .4 + rng.normal(size=n)
    base = np.full(n, .2)
    stats = metrics(np.sum(np.column_stack(moments(y, x, base)), axis=0))
    assert abs(stats[0] - np.corrcoef(y, x)[0, 1]) < 1e-12
    assert abs(stats[2] - (1 - np.sum((y-x)**2) / np.sum((y-y.mean())**2))) < 1e-12
    assert abs(stats[3] - (1 - np.sum((y-x)**2) / np.sum((y-.2)**2))) < 1e-12
    A = np.column_stack((np.ones(n), rng.normal(size=(n, 3))))
    b = np.array([.2, -.4, .7, .01])
    predicted, fitted = c.ols(A, A @ b, A)
    np.testing.assert_allclose(fitted, b, atol=1e-12, rtol=0)
    np.testing.assert_allclose(predicted, A @ b, atol=1e-12, rtol=0)
    # Purge uses the raw month's last event, even when that event is ineligible.
    e = pd.DataFrame({'month':['2020-12']*3, 'start':[10, 6400, 6500]})
    e.attrs['raw_month_ends'] = {'2020-12':10000}
    np.testing.assert_array_equal(c.trainmask(e, ['2020-12']), [True, True, False])
    X = pd.DataFrame({name: np.arange(10, dtype=float) for name in c.FULL})
    train = np.arange(10) < 8
    X.loc[0, 'fund'] = np.nan
    prep = c.Prep().fit(X, train)
    X.loc[~train, :] = 1e20
    B = prep.transform(X, ~train)
    assert prep.par['log_D'][0] == 3.5
    assert prep.par['fund'][-1]
    assert np.isfinite(B).all()
    # No selection input may advance into the validation years.
    try:
        c.load(['2021-01'], 'forbidden_selection', selection=True)
    except AssertionError:
        pass
    else:
        raise AssertionError('selection accepted a future month')
    print('PASS: empty parents, independent IC/R2/OLS, raw-end purge, train-only preprocessing, selection guard')


if __name__ == '__main__':
    main()
