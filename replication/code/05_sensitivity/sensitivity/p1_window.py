"""The paper window of P1 for the label tables (used by finish.py).

sensitivity/compute.py defines P1 as 2020-01-01 to 2022-07-08, the window of the old convergence reference (its P0).
The paper, ratio_robust, leg_data and the other stages define P1 as 2021-01-01 to 2022-07-08. The label tables are
therefore rewritten after compute.py: the old rows are renamed P1_legacy2020 and the paper window is stored as P1.
"""
import json
import pandas as pd

PAPER_P1 = ('2021-01-01', '2022-07-08')


def paper_p1(calc, e, c, f, srcs):
    """(composition, catch-up, source sets, window comparison) with P1 on the paper window and the old rows as P1_legacy2020."""
    assert 'P1_legacy2020' not in set(c.period) | set(f.period), 'the paper window was already applied to these tables'
    calc.SOURCESETS = {r.source_set: json.loads(r.paths) for r in srcs.itertuples()}
    legacy_c = c[c.period == 'P1'].copy()
    legacy_f = f[f.period == 'P1'].copy()
    assert len(legacy_c) and len(legacy_f), 'the tables hold no P1 rows'
    legacy_c['period'] = 'P1_legacy2020'
    legacy_f['period'] = 'P1_legacy2020'
    c = c[c.period != 'P1'].copy()
    f = f[f.period != 'P1'].copy()
    saved = calc.PERIODS
    calc.PERIODS = {'P1': PAPER_P1}
    try:
        cc, ff = [], []
        for name in calc.THRESHOLDS:
            a, z = calc.conv_rows(e, name)
            cc += a
            ff += z
    finally:
        calc.PERIODS = saved
    for rows in [cc, ff]:
        for r in rows:
            r['source_set'] = 'event_period_P1_2021'
    calc.SOURCESETS['event_period_P1_2021'] = calc.SOURCESETS['event_period_P1']
    srcs = pd.concat([srcs, pd.DataFrame([dict(source_set='event_period_P1_2021', paths=json.dumps(calc.SOURCESETS['event_period_P1_2021']))])], ignore_index=True)
    c = pd.concat([c, legacy_c, pd.DataFrame(cc)], ignore_index=True)
    f = pd.concat([f, legacy_f, pd.DataFrame(ff)], ignore_index=True)
    window = pd.DataFrame(ff).merge(legacy_f, on=['threshold', 'driver'], suffixes=('_paper2021', '_legacy2020'))
    window['F_ratio_difference'] = window.F_ratio_paper2021 - window.F_ratio_legacy2020
    return c, f, srcs, window
