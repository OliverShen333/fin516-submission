"""Explicit event-window analysis with independent input and output paths."""
def run(destination,monthly_path,extra_path):
    import sys as _fin_sys
    from pathlib import Path as _FinPath
    _fin_package = next((p for p in _FinPath(__file__).resolve().parents if (p / 'config.py').is_file()))
    _fin_sys.path.insert(0, str(_fin_package))
    import config as _fin_config
    import csv, numpy as np, json
    from pathlib import Path
    R = Path(_fin_config.resolve('repo', 'results'))
    OUT = destination
    T = OUT / 'tables'
    MONTHS = [f'{y}-{m:02d}' for y in range(2021, 2026) for m in range(1, 13)]
    IDX = {m: i for (i, m) in enumerate(MONTHS)}
    REPS = 9999
    S = {}
    SL = {}
    
    def blank():
        return np.full(60, np.nan)
    comp = list(csv.DictReader(open(R / '2026-12-02_monthly_consistency/tables/monthly_composition.csv')))
    a = blank()
    for r in comp:
        if r['horizon'] == '5' and r['driver'] == 'perp_dominant' and (int(r['month_n']) >= 1000):
            a[IDX[r['month']]] = float(r['share'])
    S['M1_perp_share'] = a
    ex = list(csv.DictReader(open(extra_path)))
    a = blank()
    for r in ex:
        if r['driver'] == 'all' and int(r['n']) >= 1000:
            a[IDX[r['month']]] = float(r['D_median'])
    S['M2_D_median'] = a
    for (d, short) in [('combined', 'comb'), ('spot_dominant', 'spot'), ('perp_dominant', 'perp')]:
        a = blank()
        for r in ex:
            if r['driver'] == d and int(r['n']) >= 1000:
                a[IDX[r['month']]] = float(r['follower_bp_mean'])
        S[f'M3_fbp_{short}'] = a
    mm = list(csv.DictReader(open(monthly_path)))
    for r in mm:
        if r['horizon'] != '5' or r['scale'] != 'bps' or r['D_bin'] != 'all' or (r['metric'] not in ('ic', 'rank_ic')) or (r['period'] == 'P2') or (r['value'] == ''):
            continue
        short = {'combined': 'comb', 'spot_dominant': 'spot', 'perp_dominant': 'perp'}[r['driver']]
        name = f"{('M4_ic' if r['metric'] == 'ic' else 'M5_rankic')}_{r['role'][:3]}_{short}"
        SL.setdefault(name, {}).setdefault(r['month'], []).append((r['period'], int(r['n']), float(r['value'])))
    for (name, dct) in SL.items():
        a = blank()
        for (m, l) in dct.items():
            big = max(l, key=lambda x: x[1])
            if big[1] >= 1000:
                a[IDX[m]] = big[2]
        S[name] = a
    NAMES = list(S.keys())
    assert len(NAMES) == 17, len(NAMES)
    
    def thr(name, base):
        if name.startswith(('M1', 'M4', 'M5')):
            return 0.1
        if name.startswith('M3'):
            return 0.025 if abs(base) < 0.1 else 0.25 * abs(base)
        return 0.25 * abs(base)
    
    def window(name, i, boundary=None):
        v = S[name]
        pre = [v[j] for j in range(i - 3, i) if j >= 0 and np.isfinite(v[j])]
        post = [v[j] for j in range(i + 1, i + 4) if j < 60 and np.isfinite(v[j])]
        if boundary and name in SL:
            l = sorted(SL[name].get(MONTHS[i], []))
            for (per, n, val) in l:
                if n < 1000:
                    continue
                order = {'P0': 0, 'P1': 1, 'P2a': 2, 'P2b': 3, 'P2c': 4}[per]
                (pre if order < boundary else post).append(val)
        return (pre, post)
    
    def delta(name, pre, post, seed):
        if len(pre) < 2 or len(post) < 2:
            return None
        pre = np.array(pre)
        post = np.array(post)
        d = post.mean() - pre.mean()
        rng = np.random.default_rng(seed)
        bp = rng.choice(pre, size=(REPS, len(pre))).mean(1)
        bq = rng.choice(post, size=(REPS, len(post))).mean(1)
        (lo, hi) = np.quantile(bq - bp, [0.025, 0.975])
        t = thr(name, pre.mean())
        excl = lo > 0 or hi < 0
        flag = 'change' if excl and abs(d) >= t else 'weak' if abs(d) >= t else 'no change'
        return dict(pre_mean=pre.mean(), post_mean=post.mean(), delta=d, ci_lo=lo, ci_hi=hi, thr=t, n_pre=len(pre), n_post=len(post), flag=flag)
    ev = [r for r in csv.DictReader(open(OUT / 'events.csv', encoding='utf-8-sig'))]
    sg = {r['event_id']: r for r in csv.DictReader(open(T / 'expected_signs.csv'))}
    inc = [r for r in ev if r['in_comparison'] == 'Y']
    BOUND = {'E14': 1, 'E22': 2}
    rows = []
    for r in inc:
        i = IDX[r['date'][:7]]
        for (k, name) in enumerate(NAMES):
            w = window(name, i, BOUND.get(r['event_id']))
            res = delta(name, *w, seed=20261203 + i * 17 + k) if True else None
            if res is None:
                rows.append(dict(event_id=r['event_id'], date=r['date'], series=name, flag='undetermined'))
                continue
            rows.append(dict(event_id=r['event_id'], date=r['date'], series=name, **res))
    evm = [IDX[r['date'][:7]] for r in inc]
    cand = [i for i in range(3, 57) if i not in set(evm)]
    null = {}
    for i in cand:
        for (k, name) in enumerate(NAMES):
            res = delta(name, *window(name, i), seed=20261203 + 1000 + i * 17 + k)
            null[i, name] = res
    nullabs = {n: np.array([abs(null[i, n]['delta']) for i in cand if null[i, n]]) for n in NAMES}
    for row in rows:
        if row['flag'] == 'undetermined':
            row['null_pct'] = np.nan
            continue
        arr = nullabs[row['series']]
        row['null_pct'] = float((arr <= abs(row['delta'])).mean()) if len(arr) else np.nan
    
    def sign(x):
        return 1 if x > 0 else -1 if x < 0 else 0
    for row in rows:
        s = sg[row['event_id']]
        exp = int(s['exp_D_sign']) if row['series'] == 'M2_D_median' else int(s['exp_perp_share_sign']) if row['series'] == 'M1_perp_share' else 0
        row['exp_sign'] = exp
        row['sign_match'] = '' if exp == 0 or row['flag'] == 'undetermined' else 'Y' if sign(row['delta']) == exp else 'N'
        row['evidence'] = ''
        if row['flag'] == 'change' and row['sign_match'] == 'Y' and (row['null_pct'] >= 0.9):
            row['evidence'] = 'evidence present'
        elif row['flag'] == 'change' and row['null_pct'] >= 0.9:
            row['evidence'] = 'Change exceeds random-month changes; direction unregistered or different'
        elif row['flag'] == 'change':
            row['evidence'] = 'Change comparable to random-month changes'
    cols = ['event_id', 'date', 'series', 'pre_mean', 'post_mean', 'delta', 'ci_lo', 'ci_hi', 'thr', 'n_pre', 'n_post', 'flag', 'null_pct', 'exp_sign', 'sign_match', 'evidence']
    
    def wr(path, rows, cols):
        with open(path, 'x', newline='') as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction='ignore')
            w.writeheader()
            for r in rows:
                w.writerow({c: round(r[c], 6) if isinstance(r.get(c), float) else r.get(c, '') for c in cols})
    wr(T / 'event_window_deltas.csv', rows, cols)
    nrows = [dict(month=MONTHS[i], series=n, **null[i, n]) for i in cand for n in NAMES if null[i, n]]
    wr(T / 'null_month_deltas.csv', nrows, ['month', 'series', 'pre_mean', 'post_mean', 'delta', 'ci_lo', 'ci_hi', 'thr', 'flag'])
    rng = np.random.default_rng(20261204)
    summ = []
    for n in NAMES + ['ALL']:
        ser = NAMES if n == 'ALL' else [n]
        obs = [r for r in rows if r['series'] in ser and r['flag'] != 'undetermined']
        of = np.mean([r['flag'] == 'change' for r in obs])
        k = len(obs)
        nullflags = {(i, s): null[i, s]['flag'] == 'change' for i in cand for s in ser if null[i, s]}
        pool = list(nullflags.values())
        if n == 'ALL':
            cells = list(nullflags.keys())
            fr = [np.mean([nullflags[cells[j]] for j in rng.integers(0, len(cells), k)]) for _ in range(REPS)]
        else:
            cells = list(nullflags.keys())
            arr = np.array([nullflags[c] for c in cells], float)
            fr = arr[rng.integers(0, len(arr), (REPS, k))].mean(1)
        fr = np.array(fr)
        mean_abs_obs = np.mean([abs(r['delta']) for r in obs])
        summ.append(dict(series=n, n_event_cells=k, event_flag_share=of, null_cells=len(pool), null_flag_share=float(np.mean(pool)), p_random_ge=float((fr >= of).mean()), median_abs_delta_event=float(np.median([abs(r['delta']) for r in obs])), median_abs_delta_null=float(np.median(np.concatenate([nullabs[s] for s in ser])))))
    wr(T / 'event_set_vs_random.csv', summ, list(summ[0].keys()))
    ecov = set()
    for r in inc:
        i = IDX[r['date'][:7]]
        ecov |= {i, i + 1}
    chance = np.mean([i in ecov for i in range(1, 60)])
    jr = []
    for name in NAMES:
        v = S[name]
        for i in range(1, 60):
            if np.isfinite(v[i]) and np.isfinite(v[i - 1]):
                d = v[i] - v[i - 1]
                t = thr(name, v[i - 1])
                if abs(d) >= t:
                    evs = [r['event_id'] for r in inc if IDX[r['date'][:7]] in (i - 1, i)]
                    jr.append(dict(series=name, month=MONTHS[i], prev=v[i - 1], value=v[i], jump=d, thr=t, events=';'.join(evs), explained='event present' if evs else 'no explanatory event'))
    wr(T / 'jump_months.csv', jr, list(jr[0].keys()))
    json.dump(dict(chance_cover=chance, jumps=len(jr), jumps_with_event=sum((1 for j in jr if j['events'])), events_included=len(inc), cells=len(inc) * 17, candidates=[MONTHS[i] for i in cand]), open(T / 'summary_counts.json', 'x'), ensure_ascii=False, indent=1)
    PER = [('P0', 0, 18), ('P1', 18, 26), ('P2a', 26, 36), ('P2b', 36, 48), ('P2c', 48, 60)]
    split = {IDX['2022-07'], IDX['2023-03']}
    
    def pmean(name, p):
        if name in SL:
            vals = [v for (m, l) in SL[name].items() for (per, n, v) in l if per == p and n >= 1000]
        else:
            (a, b) = {q: (x, y) for (q, x, y) in PER}[p]
            vals = [S[name][i] for i in range(a, b) if i not in split and np.isfinite(S[name][i])]
        return (float(np.mean(vals)) if vals else np.nan, len(vals))
    pr = []
    for name in NAMES:
        for (p, _, _) in PER:
            (m, n) = pmean(name, p)
            pr.append(dict(series=name, period=p, mean=m, n_months=n))
    wr(T / 'period_means.csv', pr, ['series', 'period', 'mean', 'n_months'])
    pm = {(r['series'], r['period']): r['mean'] for r in pr}
    tr = []
    for name in NAMES:
        for (a, b) in [('P0', 'P1'), ('P1', 'P2a'), ('P2a', 'P2b'), ('P2b', 'P2c')]:
            d = pm[name, b] - pm[name, a]
            t = thr(name, pm[name, a])
            bm = {('P0', 'P1'): '2022-07', ('P1', 'P2a'): '2023-03', ('P2a', 'P2b'): '2024-01', ('P2b', 'P2c'): '2025-01'}[a, b]
            bi = IDX[bm]
            evs = [r['event_id'] for r in inc if abs(IDX[r['date'][:7]] - bi) <= 1]
            tr.append(dict(series=name, transition=f'{a}->{b}', before=pm[name, a], after=pm[name, b], delta=d, thr=t, exceeds=abs(d) >= t, events_within_1_month=';'.join(evs) or 'none'))
    wr(T / 'period_transitions.csv', tr, list(tr[0].keys()))
    with open(T / 'monthly_panel.csv', 'x', newline='') as f:
        w = csv.writer(f)
        w.writerow(['month'] + NAMES + ['event_ids'])
        for (i, m) in enumerate(MONTHS):
            w.writerow([m] + ['' if np.isnan(S[n][i]) else round(S[n][i], 6) for n in NAMES] + [';'.join((r['event_id'] for r in inc if r['date'][:7] == m))])
    print('ok', len(inc), 'events;', len(cand), 'null months; chance', round(chance, 3))
