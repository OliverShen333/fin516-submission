"""Explicit extended K5S grid builder; called only after prerequisites."""
def build(ADAPTER_OUT,ADAPTER_INDEX,DEV_MONTHS,load_dev):
    """General (all-seconds) signal table, Part B of protocol signal_wf_v3. Array task k -> DEV_MONTHS[k] (2020-01..2025-12).
    Rows: every 5th calendar second (clock%5==0) with RMS2 eligibility and both-market VWAP ('grid5'), plus every RMS2 event trigger second ('event').
    All state variables use information up to and including the second t only."""
    import sys as _fin_sys
    from pathlib import Path as _FinPath
    _fin_package = next((p for p in _FinPath(__file__).resolve().parents if (p / 'config.py').is_file()))
    _fin_sys.path.insert(0, str(_fin_package))
    import config as _fin_config
    import os, sys, json, numpy as np, pandas as pd
    from pathlib import Path
    sys.path.insert(0, _fin_config.resolve('legacy', 'scripts'))
    R = Path(_fin_config.resolve('data', ''))
    D = R / 'derived'
    O = D / 'stage2_rms_full_v1'
    PR = D / 'all_months_v1/prices'
    OUT = ADAPTER_OUT
    OUT.mkdir(exist_ok=True)
    H = [1, 5]
    EPS = 1e-10
    PAD = 3600
    k = ADAPTER_INDEX
    mo = DEV_MONTHS[k]
    assert not (OUT / f'{mo}.parquet').exists()
    
    def rd(path, cols):
        return pd.read_parquet(path, columns=cols)
    FC = ['clock', 'spot', 'perp', 'basis', 'mu', 'sigma2', 'eligible2', 'reset']
    f = rd(O / 'features' / f'{mo}.parquet', FC)
    n = len(f)
    qs = {mk: rd(PR / mo / f'{mk}.parquet', ['quantity', 'buy_quantity']) for mk in ['spot', 'perp']}
    pad = 0
    if k:
        pf = rd(O / 'features' / f'{DEV_MONTHS[k - 1]}.parquet', FC).tail(PAD)
        pad = len(pf)
        f = pd.concat([pf, f], ignore_index=True)
        for mk in qs:
            qs[mk] = pd.concat([rd(PR / DEV_MONTHS[k - 1] / f'{mk}.parquet', ['quantity', 'buy_quantity']).tail(PAD), qs[mk]], ignore_index=True)
    nxt = 0
    if k + 1 < len(DEV_MONTHS):
        nf = rd(O / 'features' / f'{DEV_MONTHS[k + 1]}.parquet', FC).head(60)
        nxt = len(nf)
        f = pd.concat([f, nf], ignore_index=True)
        for mk in qs:
            qs[mk] = pd.concat([qs[mk], rd(PR / DEV_MONTHS[k + 1] / f'{mk}.parquet', ['quantity', 'buy_quantity']).head(60)], ignore_index=True)
    clock = f.clock.to_numpy()
    N = len(f)
    b = f.basis.to_numpy()
    mu = f.mu.to_numpy()
    sg = f.sigma2.to_numpy()
    el = f.eligible2.to_numpy(bool)
    rs = f.reset.to_numpy(bool)
    S = f.spot.to_numpy()
    Pp = f.perp.to_numpy()
    lS = np.log(S)
    lP = np.log(Pp)
    vS = np.isfinite(lS)
    vP = np.isfinite(lP)
    idx_all = np.arange(N)
    inmonth = (idx_all >= pad) & (idx_all < pad + n)
    grid5 = inmonth & (clock % 5 == 0) & el & vS & vP & (sg > EPS)
    ev = load_dev(['event_id', 'start'], months=[mo])
    eix = np.searchsorted(clock, ev.start.to_numpy())
    assert np.array_equal(clock[eix], ev.start.to_numpy())
    isev = np.zeros(N, bool)
    isev[eix] = True
    sel = np.flatnonzero(grid5 | isev)
    ix = sel
    out = pd.DataFrame({'clock': clock[ix], 'month': mo, 'grid5': grid5[ix], 'event': isev[ix]})
    d_ = b[ix] - mu[ix]
    out['b'] = b[ix]
    out['mu'] = mu[ix]
    out['sigma'] = sg[ix]
    out['d'] = d_
    out['z'] = d_ / sg[ix]
    out['sign'] = np.where(d_ > 0, 1, -1).astype(np.int8)
    sign = out.sign.to_numpy().astype(float)
    lp = np.log(np.column_stack([S, Pp])) * 10000.0
    grid_idx = np.arange(N)[:, None]
    last = np.maximum.accumulate(np.where(np.isfinite(lp), grid_idx, -1), axis=0)
    assert (last <= grid_idx).all()
    filled = lp[last.clip(0), np.arange(2)]
    filled[last < 0] = np.nan
    for h in H:
        pos = ix[:, None] + np.arange(-5, 2)[None, :] * h
        inside = (pos >= 0) & (pos < N)
        safe = pos.clip(0, N - 1)
        source = last[safe]
        available = inside[:, :, None] & (source >= 0)
        age = np.where(available, safe[:, :, None] - source, 32767)
        vals = np.where(available, filled[safe], np.nan)
        rr = np.diff(vals, axis=1)
        assert (source <= safe[:, :, None]).all()
        assert (source[inside[:, 6], 6] >= ix[inside[:, 6], None]).all()
        for lag in range(1, 6):
            for (j, a_) in enumerate('sp'):
                out[f'{a_}{lag}_h{h}'] = rr[:, 5 - lag, j]
        for (j, a_) in enumerate('sp'):
            out[f'y{a_}_h{h}'] = rr[:, 5, j]
            out[f'age_max_{a_}_h{h}'] = age[:, :5, j].max(1).clip(0, 32767).astype('int16')
            out[f'tage_{a_}_h{h}'] = age[:, 6, j].clip(0, 32767).astype('int16')
            out[f'tzero_{a_}_h{h}'] = inside[:, 6] & (age[:, 6, j] == h)
        out[f'hist_ok_h{h}'] = (age[:, :5] <= 5).all((1, 2))
        out[f'fut_ok_h{h}'] = inside[:, 6]
        rng = np.random.default_rng(20261203 + k + h)
        for ri in rng.choice(len(ix), min(50, len(ix)), replace=False):
            naive = np.full((7, 2), np.nan)
            for (ei, endpoint) in enumerate(pos[ri]):
                if not 0 <= endpoint < N:
                    continue
                for j in range(2):
                    q_ = int(endpoint)
                    while q_ >= 0 and (not np.isfinite(lp[q_, j])):
                        q_ -= 1
                    if q_ >= 0:
                        naive[ei, j] = lp[q_, j]
            assert np.allclose(np.diff(naive, axis=0), rr[ri], atol=1e-10, rtol=0, equal_nan=True)
    
    def csum(a):
        return np.r_[0.0, np.cumsum(np.nan_to_num(a, nan=0.0))]
    
    def roll(c, i):
        return c[i] - c[np.maximum(0, i - 120)]
    cnt = np.minimum(np.maximum(ix - 0, 0), 120).astype(float)
    cnt = np.where(ix >= 120, 120, ix).astype(float)
    ret = []
    for (lp, v) in [(lS, vS), (lP, vP)]:
        r = np.r_[np.nan, 10000.0 * np.diff(lp)]
        r[~np.r_[False, np.diff(clock) == 1]] = np.nan
        ret.append(r)
    rv2 = 0.5 * (ret[0] ** 2 + ret[1] ** 2)
    rvok = np.isfinite(rv2)
    rn = roll(csum(rvok.astype(float)), ix)
    out['pre_vol_bps'] = np.where(rn >= 20, np.sqrt(roll(csum(rv2), ix) / np.maximum(rn, 1)), np.nan)
    paired = vS & vP
    out['pair_active'] = 100 * roll(csum(paired.astype(float)), ix) / cnt
    for (mk, lp, v) in [('spot', lS, vS), ('perp', lP, vP)]:
        q = qs[mk].quantity.to_numpy()
        bq = qs[mk].buy_quantity.to_numpy()
        px = np.exp(lp)
        quote = np.where(v, q * px, 0.0)
        qq = roll(csum(q), ix)
        bb = roll(csum(bq), ix)
        out[f'pre_{mk}_quote_per_second'] = roll(csum(quote), ix) / cnt
        out[f'pre_{mk}_imbalance'] = np.divide(2 * bb - qq, qq, out=np.full(len(ix), np.nan), where=qq > 0)
    normal = el & (np.abs(b - mu) <= 2 * sg)
    prev = np.r_[-1, np.maximum.accumulate(np.where(normal, idx_all, -1))[:-1]]
    lastreset = np.maximum.accumulate(np.where(rs, idx_all, -1))
    a = prev[ix]
    has = (a >= 0) & (a >= lastreset[ix])
    sa = np.maximum(a, 0)
    out['since_anchor_s'] = np.where(has, clock[ix] - clock[sa], np.nan)
    out['ws_push'] = np.where(has, -sign * 10000.0 * (lS[ix] - lS[sa]), np.nan)
    out['wp_push'] = np.where(has, sign * 10000.0 * (lP[ix] - lP[sa]), np.nan)
    out['wm_push'] = np.where(has, -sign * (mu[ix] - mu[sa]), np.nan)
    fe = pd.read_parquet(D / 'stage3_formation_v1/formation_rms2.parquet', columns=['start', 'end'], filters=[('start', '<', 1796083200)]).sort_values('start')
    st = fe.start.to_numpy()
    en = fe.end.to_numpy()
    pos = np.searchsorted(st, clock[ix], side='left') - 1
    okp = pos >= 0
    pp = np.maximum(pos, 0)
    act = okp & (clock[ix] < en[pp])
    out['active_event'] = act
    out['since_trigger_s'] = np.where(act, clock[ix] - st[pp], np.nan)
    fd = pd.read_parquet(D / 'stage3_funding_v1/funding.parquet', columns=['calc_time', 'funding_bps'], filters=[('calc_time', '<', 1796083200000)])
    ft = fd.calc_time.to_numpy()
    t = clock[ix].astype(float) * 1000
    ii = np.searchsorted(ft + 60000, t, side='right') - 1
    valid = ii >= 0
    safe = np.maximum(ii, 0)
    age = (t - ft[safe]) / 1000
    valid &= age <= 28860
    out['funding_valid'] = valid
    out['funding_bps'] = np.where(valid, fd.funding_bps.to_numpy()[safe], np.nan)
    out['to_settlement_s'] = ((np.floor(t / 28800000) + 1) * 28800000 - t) / 1000
    out['day'] = pd.to_datetime(out.clock - 1, unit='s', utc=True).dt.strftime('%Y-%m-%d')
    ev_ids = dict(zip(ev.start.to_numpy(), ev.event_id.to_numpy()))
    out['event_id'] = out.clock.map(ev_ids)
    old = out[['grid5', 'event']].copy() if mo.startswith('2026') else pd.read_parquet(D / 'general_dataset_v1' / f'{mo}.parquet', columns=['grid5', 'event'])
    assert int(old.grid5.sum()) == int(out.grid5.sum())
    assert int(old.event.sum()) == int(out.event.sum())
    keep = out.hist_ok_h1.to_numpy(bool) & (out.clock.to_numpy() + 5 <= 1796083199)
    counts = dict(month=mo, old_grid5=int(old.grid5.sum()), candidate_grid5=int(out.grid5.sum()), candidate_event=int(out.event.sum()), history_excluded_grid5=int((out.grid5 & ~out.hist_ok_h1).sum()), calendar_excluded_grid5=int((out.grid5 & (out.clock + 5 > 1796083199)).sum()), calendar_excluded_event=int((out.event & (out.clock + 5 > 1796083199)).sum()), history_excluded_event=int((out.event & ~out.hist_ok_h1).sum()))
    out = out.loc[keep].copy()
    assert (out.clock % 5 == 0)[out.grid5].all() and out.clock.is_unique
    assert np.isfinite(out[['ys_h1', 'yp_h1', 'ys_h5', 'yp_h5']]).all().all()
    assert np.isfinite(out[[f'{a}{j}_h1' for a in 'sp' for j in range(1, 6)]]).all().all()
    assert (out[['age_max_s_h1', 'age_max_p_h1']] <= 5).all().all()
    lags = pd.read_parquet(D / 'signal_dataset_v1/lags_v4/K5' / f'{mo}.parquet')
    common = out.loc[out.event, ['event_id'] + [f'{a}{j}_h{h}' for h in H for a in 'sp' for j in range(1, 6)] + [f'y{a}_h{h}' for h in H for a in 'sp']].merge(lags, on='event_id', suffixes=('_new', '_old'), validate='one_to_one')
    errs = []
    for col in common:
        if col.endswith('_new'):
            err = float(np.nanmax(np.abs(common[col] - common[col[:-4] + '_old']), initial=0))
            errs.append(err)
            assert err <= 1e-10, (col, err)
    counts.update(rows=len(out), grid5=int(out.grid5.sum()), event=int(out.event.sum()), event_lags_max_abs_diff=max(errs), common_event_n=len(common), naive_checks=100, qualification_pass=True, causal_sources_pass=True, targets_finite=True)
    assert counts['old_grid5'] - counts['grid5'] == counts['history_excluded_grid5'] + counts['calendar_excluded_grid5']
    out.to_parquet(OUT / f'{mo}.parquet', index=False, compression='zstd')
    (OUT / 'qc').mkdir(exist_ok=True)
    (OUT / 'qc' / f'{mo}.json').write_text(json.dumps(counts, indent=2))
    print('GENERAL_K5S', json.dumps(counts), flush=True)
