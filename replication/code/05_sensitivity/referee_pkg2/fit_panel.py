"""Frozen predictions only; run numerical work inside Slurm."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import analytic as _parity
"""Event walk-forward under causal history-age rules K5/K1; old strict parity mode is read-only.
One array task is one DEV validation month, all five horizons; float32 predictions, float64 fitting."""
import os, sys, time, json, resource, numpy as np, pandas as pd
sys.path.insert(0, _fin_config.resolve('legacy', 'scripts'))
from scipy.stats import rankdata
from signal_io import load_dev, DEV_MONTHS, ROOT
PARITY = os.environ.get('WF_PARITY') == '1'
LAGS = ROOT / os.environ.get('LAGS_DIR', 'lags_v4/K5')
OUT = ROOT.parent / 'wf_v34_referee_pkg2/import_guard'
OUT.mkdir(parents=True, exist_ok=True)
REQUIRED = ['L0', 'DEV', 'DRV', 'DEV_DRV', 'B1s_own', 'B1s_oth', 'B1s', 'B1s_DRV', 'B1s_DEV', 'B1s_DEV_DRV', 'B1s_DEV_FORM', 'B1s_DEV_FORM_STATE', 'FULL1s', 'FULL1s_AGE', 'B_own', 'B', 'B_DEV_FORM_STATE_FUND']
HOR = [int(x) for x in os.environ.get('V9_HORIZONS', '1,5,60').split(',')]
MODE = os.environ.get('V9_MODE', 'roll')
OLD_K5 = os.environ.get('V9_OLD_K5') == '1'
RAW = ['event_id', 'month', 'day', 'start', 'sign', 'driver', 'sigma0', 'D', 'log_D', 'log_sigma0', 'q', 'spot_push_bps', 'perp_push_bps', 'formation_seconds', 'formation_has_gap', 'form_spot_imbalance', 'form_perp_imbalance', 'pre_vol_bps', 'pre_spot_quote_per_second', 'pre_perp_quote_per_second', 'pre_spot_imbalance', 'pre_perp_imbalance', 'pre_pair_active_pct', 'overlaps_prior_event', 'same_second_reversal', 'same_second_reentry', 'funding_valid', 'funding_bps', 'to_settlement_s']
GRP = {'DEV': ['log_D', 'log_sigma0', 'sign'], 'B': [f's{k}' for k in range(1, 6)] + [f'p{k}' for k in range(1, 6)], 'B1s': [f's{k}_1s' for k in range(1, 6)] + [f'p{k}_1s' for k in range(1, 6)], 'FORM': ['q', 'drv_spot', 'drv_perp', 'spot_push', 'perp_push', 'log_form_s', 'gap', 'form_spot_imb', 'form_perp_imb'], 'STATE': ['log_pre_vol', 'act_common', 'act_ratio', 'pre_spot_imb', 'pre_perp_imb', 'pair_active', 'overlaps_prior_event', 'same_second_reversal', 'same_second_reentry'], 'FUND': ['fund', 'fund_x_sign', 'near30', 'log_to_settle', 'fund_valid'], 'DRV': ['q', 'drv_spot', 'drv_perp'], 'ROLE': [f'ini{k}' for k in range(1, 6)] + [f'fol{k}' for k in range(1, 6)]}
ALLCOLS = GRP['DEV'] + GRP['B'] + GRP['B1s'] + GRP['FORM'] + GRP['STATE'] + GRP['FUND'] + GRP['ROLE']
ONLY = set(os.environ['WF_LAYERS'].split(',')) if os.environ.get('WF_LAYERS') else None
if ONLY is None and (not PARITY):
    ONLY = set(REQUIRED)
if not PARITY:
    GRP['AGE'] = ['log_age_max_s', 'log_age_max_p']
    ALLCOLS += GRP['AGE']
assert not any(('tage' in c or 'tzero' in c for c in ALLCOLS)), 'evaluation-only target age excluded from features'
NEW_LAYERS = {'B1s_oth', 'B1s_ini', 'B1s_fol', 'B_role', 'FULL_role', 'DRV', 'DEV_DRV', 'B1s_DRV', 'B1s_DEV_DRV'}
SE_LAYERS = {'B', 'B1s', 'B_DEV_FORM_STATE_FUND', 'FULL1s'}

def layer_groups(own, own1s=(), oth1s=()):
    return {'B1s_own': list(own1s), 'B1s_oth': list(oth1s), 'B1s_ini': [f'ini{k}' for k in range(1, 6)], 'B1s_fol': [f'fol{k}' for k in range(1, 6)], 'B_role': GRP['ROLE'], 'FULL_role': GRP['ROLE'] + GRP['DEV'] + GRP['FORM'] + GRP['STATE'] + GRP['FUND'], 'DRV': GRP['DRV'], 'DEV_DRV': GRP['DEV'] + GRP['DRV'], 'B1s_DRV': GRP['B1s'] + GRP['DRV'], 'B1s_DEV_DRV': GRP['B1s'] + GRP['DEV'] + GRP['DRV'], 'DEV': GRP['DEV'], 'B_own': own, 'B': GRP['B'], 'B1s': GRP['B1s'], 'B_DEV': GRP['B'] + GRP['DEV'], 'B_DEV_FORM': GRP['B'] + GRP['DEV'] + GRP['FORM'], 'B_DEV_FORM_STATE': GRP['B'] + GRP['DEV'] + GRP['FORM'] + GRP['STATE'], 'B_DEV_FORM_STATE_FUND': GRP['B'] + GRP['DEV'] + GRP['FORM'] + GRP['STATE'] + GRP['FUND'], 'B1s_DEV': GRP['B1s'] + GRP['DEV'], 'B1s_DEV_FORM': GRP['B1s'] + GRP['DEV'] + GRP['FORM'], 'B1s_DEV_FORM_STATE': GRP['B1s'] + GRP['DEV'] + GRP['FORM'] + GRP['STATE'], 'FULL1s': GRP['B1s'] + GRP['DEV'] + GRP['FORM'] + GRP['STATE'] + GRP['FUND']}
LAYERS = ['DEV', 'B_own', 'B', 'B1s_own', 'B1s', 'B_DEV', 'B_DEV_FORM', 'B_DEV_FORM_STATE', 'B_DEV_FORM_STATE_FUND', 'B1s_DEV', 'B1s_DEV_FORM', 'B1s_DEV_FORM_STATE', 'FULL1s', 'B1s_oth', 'B1s_ini', 'B1s_fol', 'B_role', 'FULL_role', 'DRV', 'DEV_DRV', 'B1s_DRV', 'B1s_DEV_DRV']
if not PARITY:
    LAYERS += ['FULL1s_AGE']
_old_layer_groups = layer_groups

def layer_groups(own, own1s=(), oth1s=()):
    result = _old_layer_groups(own, own1s, oth1s)
    if not PARITY:
        result['FULL1s_AGE'] = result['FULL1s'] + GRP['AGE']
    return result
_v9_groups = layer_groups

def layer_groups(own, own1s=(), oth1s=()):
    r = _v9_groups(own, own1s, oth1s)
    full = r['FULL1s']
    groups = {'DEV': GRP['DEV'], 'DRV': GRP['DRV'], 'RECENT1S': ['s1_1s', 'p1_1s'], 'SPOT_LAGS': GRP['B1s'][:5], 'PERP_LAGS': GRP['B1s'][5:], 'STATE': GRP['STATE']}
    for (g, cols) in groups.items():
        r['DROP_' + g] = [c for c in full if c not in cols]
    return r
LAYERS = ['DEV', 'DRV', 'DEV_DRV', 'B1s_own', 'B1s', 'B1s_DEV', 'B1s_DEV_DRV', 'FULL1s'] + ['DROP_' + g for g in ['DEV', 'DRV', 'RECENT1S', 'SPOT_LAGS', 'PERP_LAGS', 'STATE']]
if MODE != 'roll':
    LAYERS = ['B1s', 'FULL1s']
ONLY = set(os.environ['WF_LAYERS'].split(',')) if os.environ.get('WF_LAYERS') else set(LAYERS)
SE_LAYERS = set()

def build(e, norm, h):
    nz = e.D.to_numpy() if norm else 1.0
    sg = e.sign.to_numpy()
    f = {}
    for k in range(1, 6):
        f[f's{k}'] = e[f's{k}_h{h}'].to_numpy() * sg / nz
        f[f'p{k}'] = e[f'p{k}_h{h}'].to_numpy() * sg / nz
        f[f's{k}_1s'] = e[f's{k}_h1'].to_numpy() * sg / nz
        f[f'p{k}_1s'] = e[f'p{k}_h1'].to_numpy() * sg / nz
    f['log_D'] = e.log_D
    f['log_sigma0'] = e.log_sigma0
    f['sign'] = e.sign
    f['q'] = e.q
    f['drv_spot'] = (e.driver == 'spot_dominant').astype(float)
    f['drv_perp'] = (e.driver == 'perp_dominant').astype(float)
    f['spot_push'] = e.spot_push_bps / nz
    f['perp_push'] = e.perp_push_bps / nz
    f['log_form_s'] = np.log1p(e.formation_seconds)
    f['gap'] = e.formation_has_gap.astype(float)
    f['form_spot_imb'] = e.form_spot_imbalance
    f['form_perp_imb'] = e.form_perp_imbalance
    sq = np.log1p(e.pre_spot_quote_per_second)
    pq = np.log1p(e.pre_perp_quote_per_second)
    f['log_pre_vol'] = np.log1p(e.pre_vol_bps)
    f['act_common'] = 0.5 * (sq + pq)
    f['act_ratio'] = pq - sq
    f['pre_spot_imb'] = e.pre_spot_imbalance
    f['pre_perp_imb'] = e.pre_perp_imbalance
    f['pair_active'] = e.pre_pair_active_pct
    for c in ['overlaps_prior_event', 'same_second_reversal', 'same_second_reentry']:
        f[c] = e[c].astype(float)
    fv = e.funding_valid.astype(bool)
    fb = np.where(fv, e.funding_bps, np.nan)
    f['fund'] = fb
    f['fund_x_sign'] = fb * e.sign
    f['near30'] = (e.to_settlement_s <= 1800).astype(float)
    f['log_to_settle'] = np.log1p(e.to_settlement_s)
    f['fund_valid'] = fv.astype(float)
    spotled = e.q.to_numpy(float) >= 0.5
    for k in range(1, 6):
        f[f'ini{k}'] = np.where(spotled, f[f's{k}_1s'], f[f'p{k}_1s'])
        f[f'fol{k}'] = np.where(spotled, f[f'p{k}_1s'], f[f's{k}_1s'])
    if not PARITY:
        f['log_age_max_s'] = np.log1p(e[f'age_max_s_h{h}'])
        f['log_age_max_p'] = np.log1p(e[f'age_max_p_h{h}'])
    return pd.DataFrame(f)

def solve_gram(G, b):
    """Minimum-norm solution of the normal equations via a symmetric eigen decomposition (equals the lstsq minimum-norm OLS solution when the
    design has exactly collinear columns, e.g. identical missing-value indicators). Near-singular but full-rank cases (condition > 1e9) are handled by the caller with lstsq."""
    (w, V) = np.linalg.eigh(G)
    cut = 1e-12 * w.max()
    keep = w > cut
    nz = w[keep]
    cond = w.max() / nz.min() if keep.any() else np.inf
    if cond > 1000000000.0:
        return (None, int((~keep).sum()))
    inv = np.where(keep, 1.0 / np.where(keep, w, 1.0), 0.0)
    return (V @ (inv * (V.T @ b)), int((~keep).sum()))

def main():
    k = 0
    T = {}
    overall = time.perf_counter()
    t0 = overall
    if MODE == 'loo':
        fold = k // 3
        h = [1, 5, 60][k % 3]
        HOR[:] = [h]
        tm = ['P0', 'P1', 'P2'][fold]
        tr = DEV_MONTHS[12:]
        readmonths = tr
    else:
        tm = DEV_MONTHS[12 + k]
        tr = DEV_MONTHS[0 if MODE == 'exp' else k:12 + k]
        readmonths = tr + [tm]
    manifest = OUT / 'input_manifests'
    manifest.mkdir(exist_ok=True)
    (manifest / f'{tm}_{k}.json').write_text(json.dumps({'months': readmonths, 'mode': MODE}))
    if (OUT / 'timing' / f'{tm}_{k}.json').exists():
        raise FileExistsError('completed task already exists')
    e = load_dev(RAW, readmonths)
    T['read_events'] = time.perf_counter() - t0
    t0 = time.perf_counter()
    extra = ['fut_ok'] if PARITY else ['age_max_s', 'age_max_p', 'tage_s', 'tage_p', 'tzero_s', 'tzero_p']
    lagc = [f'{a}{j}_h{h}' for h in sorted(set(HOR + [1])) for a in 'sp' for j in range(1, 6)] + [f'{n}_h{h}' for h in sorted(set(HOR + [1])) for n in ['ys', 'yp', 'hist_ok'] + extra]
    lag = pd.concat([pd.read_parquet(LAGS / f'{m}.parquet', columns=['event_id'] + lagc) for m in readmonths], ignore_index=True)
    T['read_lags'] = time.perf_counter() - t0
    t0 = time.perf_counter()
    e = e.merge(lag, on='event_id', how='left', validate='one_to_one')
    T['merge'] = time.perf_counter() - t0
    if MODE == 'loo':
        b0 = int(pd.Timestamp('2022-07-08', tz='UTC').timestamp())
        b1 = int(pd.Timestamp('2023-03-22', tz='UTC').timestamp())
        st = e.start.to_numpy()
        period = np.where(st < b0, 0, np.where(st < b1, 1, 2))
        inte = period == fold
        intr = ~inte
        bounds = [b0] if fold == 0 else [b0, b1] if fold == 1 else [b1]
        for boundary in bounds:
            intr &= np.abs(st - boundary) > 3600
        assert not (intr & inte).any()
        T['boundary_evidence'] = [{'boundary': b, 'nearest_train_distance_s': int(np.min(np.abs(st[intr] - b)))} for b in bounds]
    else:
        train_end = e.start[e.month.isin(tr).to_numpy()].max()
        intr = e.month.isin(tr).to_numpy() & (e.start <= train_end - 3600).to_numpy()
        inte = (e.month == tm).to_numpy()
    d = OUT / 'tasks'
    d.mkdir(exist_ok=True)
    (OUT / 'timing').mkdir(exist_ok=True)
    sg = e.sign.to_numpy()
    Dv = e.D.to_numpy()
    T['per_horizon'] = {}
    fallbacks = 0
    rankdef = 0
    for h in HOR:
        th = {'preprocess': 0.0, 'gram': 0.0, 'solve': 0.0, 'evaluate': 0.0, 'se': 0.0, 'write': 0.0}
        res = []
        coef = []
        CS = sg * e[f'ys_h{h}'].to_numpy()
        CP = -sg * e[f'yp_h{h}'].to_numpy()
        TG = {'Y_cs_norm': CS / Dv, 'Y_cp_norm': CP / Dv, 'Y_diff_norm': (CS - CP) / Dv, 'Y_cs_bps': CS, 'Y_cp_bps': CP}
        for rule in ['strict'] if PARITY else ['main']:
            if PARITY:
                elig = (e[f'hist_ok_h{h}'] & e[f'fut_ok_h{h}']).to_numpy(bool)
            else:
                elig = e['hist_ok_h1'].to_numpy(bool).copy()
                if OLD_K5:
                    elig &= e[f'hist_ok_h{h}'].to_numpy(bool)
                end_second = int(pd.Period('2026-11' if ADAPTER_MONTH.startswith('2026') else '2025-12', freq='M').end_time.value // 1000000000)
                elig &= e.start.to_numpy() + h <= end_second
            istr = intr & elig
            iste = inte & elig
            assert not (istr & iste).any()
            if MODE != 'loo':
                assert e.start[istr].max() < e.start[iste].min()
            preds = pd.DataFrame({'event_id': e.event_id[iste].to_numpy(), 'month': e.month[iste].to_numpy(), 'day': e.day[iste].to_numpy(), 'sign': e.sign[iste].to_numpy(), 'start': e.start[iste].to_numpy(), 'D': e.D[iste].to_numpy(), 'driver': e.driver[iste].to_numpy(), 'act_common': (0.5 * (np.log1p(e.pre_spot_quote_per_second[iste]) + np.log1p(e.pre_perp_quote_per_second[iste]))).to_numpy()})
            if not PARITY:
                for c in ['tage_s', 'tage_p', 'tzero_s', 'tzero_p']:
                    preds[c] = e.loc[iste, f'{c}_h{h}'].to_numpy()
            for norm in [True, False]:
                tp = time.perf_counter()
                X = build(e, norm, h)
                names = ['intercept']
                ztr = [np.ones(istr.sum())]
                zte = [np.ones(iste.sum())]
                owner = {'intercept': 'intercept'}
                for c in ALLCOLS:
                    v = X[c].to_numpy(float)
                    vt = v[istr]
                    fin = np.isfinite(vt)
                    m = np.median(vt[fin]) if fin.any() else 0.0
                    vv = np.where(fin, vt, m)
                    (a, b) = np.quantile(vv, [0.005, 0.995])
                    vv = np.clip(vv, a, b)
                    mu = vv.mean()
                    s = vv.std() or 1.0
                    flag = (~fin).any()
                    if not PARITY and c in GRP['B1s']:
                        assert np.isfinite(v[istr | iste]).all(), ('qualified lag feature finite', h, c)
                        assert not flag
                    for (arr, sel, out) in [(vt, istr, ztr), (v[iste], iste, zte)]:
                        miss = ~np.isfinite(arr)
                        zz = np.clip(np.where(miss, m, arr), a, b)
                        out.append((zz - mu) / s)
                        if flag and c != 'fund_valid':
                            out.append(miss.astype(float))
                    names.append(c)
                    owner[c] = c
                    if flag and c != 'fund_valid':
                        names.append('miss_' + c)
                Ztr = np.column_stack(ztr)
                Zte = np.column_stack(zte)
                colstd = Ztr.std(axis=0)
                th['preprocess'] += time.perf_counter() - tp
                colidx = {n: i for (i, n) in enumerate(names)}
                tg = [t for t in TG if t.endswith('norm') == norm]
                Ytr = []
                Yte = []
                mu0 = []
                Yraw = []
                for t in tg:
                    y = TG[t]
                    yr = y[istr]
                    (lo, hi) = np.quantile(yr, [0.01, 0.99])
                    Ytr.append(np.clip(yr, lo, hi))
                    mu0.append(Ytr[-1].mean())
                    Yte.append(y[iste])
                    Yraw.append(yr)
                Ytr = np.column_stack(Ytr)
                tg_ = time.perf_counter()
                G = Ztr.T @ Ztr
                XtY = Ztr.T @ Ytr
                if globals().get('AUDIT_HOOK') is not None:
                    AUDIT_HOOK(h,norm,e.event_id[istr].to_numpy(),e.event_id[iste].to_numpy(),names,Ztr,Zte,Ytr,G,XtY)
                th['gram'] += time.perf_counter() - tg_
                rk_tr = [rankdata(y) for y in Yraw]
                rk_te = [rankdata(y) for y in Yte]
                for (j, t) in enumerate(tg):
                    sst = ((Yte[j] - mu0[j]) ** 2).sum()
                    s = pd.Series(np.nan, index=preds.event_id.to_numpy())
                    preds[f'{t}_actual'] = Yte[j]
                    preds[f'{t}_L0'] = mu0[j]
                    res.append(dict(rule=rule, horizon=h, target=t, layer='L0', n_train=int(istr.sum()), n_test=int(iste.sum()), sse=sst, sst=sst, oos_r2=0.0, r2_in=0.0))
                own_map = {'Y_cs': GRP['B'][:5], 'Y_cp': GRP['B'][5:]}
                own1s_map = {'Y_cs': GRP['B1s'][:5], 'Y_cp': GRP['B1s'][5:]}
                oth1s_map = {'Y_cs': GRP['B1s'][5:], 'Y_cp': GRP['B1s'][:5]}
                for layer in LAYERS:
                    if ONLY is not None and layer not in ONLY:
                        continue
                    if PARITY and layer in ('B1s_own', 'B1s', 'FULL1s', 'B1s_DEV', 'B1s_DEV_FORM', 'B1s_DEV_FORM_STATE') and (h == 1):
                        continue
                    if not PARITY and h != 1 and (layer in ('B_own', 'B', 'B_DEV_FORM_STATE_FUND')):
                        continue
                    for (j, t) in enumerate(tg):
                        own = own_map.get(t[:4], [])
                        own1s = own1s_map.get(t[:4], [])
                        oth1s = oth1s_map.get(t[:4], [])
                        if layer == 'B_own' and (not own):
                            continue
                        if layer in ('B1s_own', 'B1s_oth') and (not own1s):
                            continue
                        cols = layer_groups(own, own1s, oth1s)[layer]
                        sel = ['intercept']
                        for c in cols:
                            sel.append(c)
                            if 'miss_' + c in colidx:
                                sel.append('miss_' + c)
                        idx = [0] + [colidx[n] for n in sel[1:] if colstd[colidx[n]] > 1e-12]
                        nm = [names[i] for i in idx]
                        ts = time.perf_counter()
                        Gs = G[np.ix_(idx, idx)]
                        (beta, nul) = solve_gram(Gs, XtY[idx, j])
                        rankdef += int(nul > 0)
                        if beta is None:
                            fallbacks += 1
                            beta = np.linalg.lstsq(Ztr[:, idx], Ytr[:, j], rcond=None)[0]
                        th['solve'] += time.perf_counter() - ts
                        te = time.perf_counter()
                        yin = Ztr[:, idx] @ beta
                        yh = Zte[:, idx] @ beta
                        yr = Yraw[j]
                        yte = Yte[j]
                        ra = Ytr[:, j] - yin
                        sst = ((yte - mu0[j]) ** 2).sum()
                        sse = ((yte - yh) ** 2).sum()
                        r2in = 1 - ((yr - yin) ** 2).sum() / ((yr - yr.mean()) ** 2).sum()
                        res.append(dict(rule=rule, horizon=h, target=t, layer=layer, n_train=int(istr.sum()), n_test=int(iste.sum()), sse=sse, sst=sst, oos_r2=1 - sse / sst, r2_in=float(r2in), ic_in=float(np.corrcoef(yin, yr)[0, 1]), ic_rank_in=float(np.corrcoef(rankdata(yin), rk_tr[j])[0, 1]) if layer in SE_LAYERS else np.nan, ic=float(np.corrcoef(yh, yte)[0, 1]), ic_rank=float(np.corrcoef(rankdata(yh), rk_te[j])[0, 1])))
                        preds[f'{t}_{layer}'] = yh
                        th['evaluate'] += time.perf_counter() - te
                        if layer in SE_LAYERS:
                            tse = time.perf_counter()
                            Zs = Ztr[:, idx]
                            inv = np.linalg.pinv(Gs)
                            xe = Zs * ra[:, None]
                            cov = inv @ (xe.T @ xe) @ inv * len(ra) / (len(ra) - len(idx))
                            se = np.sqrt(np.maximum(np.diag(cov), 0))
                            th['se'] += time.perf_counter() - tse
                        else:
                            se = np.full(len(idx), np.nan)
                        for (n_, b_, s_) in zip(nm, beta, se):
                            coef.append(dict(rule=rule, horizon=h, test_month=tm, target=t, layer=layer, term=n_, coef=b_, hc1_se=s_))
            if h == 1 and (not PARITY):
                for target in TG:
                    if f'{target}_FULL1s' in preds and f'{target}_B_DEV_FORM_STATE_FUND' in preds:
                        assert np.allclose(preds[f'{target}_FULL1s'], preds[f'{target}_B_DEV_FORM_STATE_FUND'], atol=1e-09, rtol=0), 'h1 FULL1s duplicate predictions'
                        a = next((x for x in res if x['target'] == target and x['layer'] == 'FULL1s'))
                        b = next((x for x in res if x['target'] == target and x['layer'] == 'B_DEV_FORM_STATE_FUND'))
                        for c in ['oos_r2', 'sse', 'sst', 'r2_in', 'ic_in', 'ic_rank_in', 'ic', 'ic_rank']:
                            assert (_parity.matches(a[c], b[c]) if c in ("sse", "sst") else np.isclose(a[c], b[c], atol=1e-09, rtol=0, equal_nan=True)), ('h1 duplicate metric', target, c, a[c], b[c])
            for c in preds:
                if c.startswith('Y_'):
                    preds[c] = preds[c].astype('float32')
            tw = time.perf_counter()
            preds.to_parquet(d / f'{tm}_h{h}_{rule}_preds.parquet', index=False, compression='zstd')
            th['write'] += time.perf_counter() - tw
        tw = time.perf_counter()
        pd.DataFrame(res).assign(test_month=tm, train_start=tr[0], train_end=tr[-1]).to_csv(d / f'{tm}_h{h}_metrics.csv', index=False)
        pd.DataFrame(coef).to_csv(d / f'{tm}_h{h}_coef.csv', index=False)
        th['write'] += time.perf_counter() - tw
        T['per_horizon'][h] = {a: round(b, 2) for (a, b) in th.items()}
    T['solve_fallbacks_lstsq'] = fallbacks
    T['rank_deficient_min_norm_solves'] = rankdef
    T['peak_rss_mb'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    T['total_s'] = sum((v for (kk, v) in T.items() if kk in ('read_events', 'read_lags', 'merge'))) + sum((sum(x.values()) for x in T['per_horizon'].values()))
    T['wall_s'] = time.perf_counter() - overall
    T['feature_columns'] = ALLCOLS
    T['no_target_age_features'] = True
    T['cpus'] = os.environ.get('SLURM_CPUS_PER_TASK')
    (OUT / 'timing' / f'{tm}_{k}.json').write_text(json.dumps(T, indent=1, default=float))
    print('WF9', tm, round(T['total_s'], 1), 's rss', round(T['peak_rss_mb']), 'MB', flush=True)
