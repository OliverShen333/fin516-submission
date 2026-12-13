"""Independent sufficient-statistic, median and dated-cost checks."""
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from metrics import moments, values
from trading import weighted_medians, costs
from safety import RESULT


def main():
    x = np.array([1., 1., 3., 4., 6.])
    y = np.array([5., 2., 2., 1., 3.])
    point = values(np.asarray(moments(y, x, np.zeros(5))).sum(1))
    expected = np.array([pearsonr(x, y).statistic, spearmanr(x, y).statistic,
                         1 - np.sum((y-x)**2)/np.sum((y-y.mean())**2),
                         1 - np.sum((y-x)**2)/np.sum(y*y)])
    assert np.allclose(point[:4], expected, atol=1e-12)
    v = np.array([-4., -1., 0., 2., 9.])
    di = np.array([0, 0, 1, 1, 2])
    weights = np.array([[2, 0, 1], [0, 2, 1], [0, 0, 0], [1, 1, 1]], dtype=np.int16)
    prefix = np.zeros((5, 3), np.int32)
    prefix[np.arange(5), di] = 1
    np.cumsum(prefix, axis=0, out=prefix)
    actual = weighted_medians(prefix, weights, v)
    expected_medians = [np.median(np.repeat(v, w[di])) if np.sum(w[di]) else np.nan for w in weights]
    assert np.allclose(actual, expected_medians, equal_nan=True, atol=0)
    enter = pd.to_datetime(['2022-07-08 13:59:59+00:00', '2022-07-08 14:00:00+00:00',
                            '2023-03-21 23:59:59+00:00', '2023-03-22 00:00:00+00:00']).astype('int64')//10**9
    d = pd.DataFrame({'start': enter})
    assert np.array_equal(costs(d, 0)['retail_dated'][0], [28, 8, 8, 28])
    assert np.array_equal(costs(d, 0)['VIP9_dated'][0], [11.4, 3.4, 3.4, 11.4])
    assert costs(d, 1)['retail_dated'][0][0] == 8
    (RESULT/'tables').mkdir(parents=True, exist_ok=True)
    pd.DataFrame([dict(test='metrics_independent', passed=True, error=np.max(abs(point[:4]-expected))),
                  dict(test='weighted_medians_duplicate_events', passed=True, error=0),
                  dict(test='entry_time_cost_boundaries', passed=True, error=0)]).to_csv(RESULT/'tables/numeric_tests.csv', index=False)
    print('NUMERIC_TESTS_PASS', flush=True)


if __name__ == '__main__':
    main()
