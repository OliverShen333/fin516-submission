"""Figure 4: R^2 lost when one feature group is removed and the model refitted, h = 5, 95% day-block intervals.
Trees: results/2026-12-05_final23_diag/tables/tree_group_retrain.csv (2021-2025; ledger p47.grp.*) and results/2026-12-06_referee_pkg2/tables/C_group_retrain_2026.csv (2026).
OLS: results/2026-12-07_ols_groups/tables/A_ols_group_removal.csv (sample ALL, primary_for_figure4)."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import pandas as pd, numpy as np
from figstyle import *
apply()
g = pd.read_csv(RESULTS / "2026-12-05_final23_diag/tables/tree_group_retrain.csv")
g = g[(g.period == "ALL") & (g.h == 5) & (g.model == "TREE") & (g.subset == "ALL")]
g26 = pd.read_csv(RESULTS / "2026-12-06_referee_pkg2/tables/C_group_retrain_2026.csv")
o = pd.read_csv(RESULTS / "2026-12-07_ols_groups/tables/A_ols_group_removal.csv")
o = o[(o.primary_for_figure4 == True) & (o.horizon == 5)]
order = ["MOMENTUM", "DEV", "DRV", "FORM", "FUND"]
names = {"MOMENTUM": "Recent returns", "DEV": "Deviation", "DRV": "Driver", "FORM": "Formation", "FUND": "Funding"}
def tree(src, tgt):
    s_ = src[src.target == tgt].set_index("drop").loc[order]
    return 100 * s_.delta_r2, 100 * s_.delta_r2_lo, 100 * s_.delta_r2_hi
def ols(sample, t, scale):
    s_ = o[(o["sample"] == sample) & (o.target == t) & (o.scale == scale)].set_index("group").loc[order]
    return s_.delta_r2_pp, s_.delta_r2_pp_lo, s_.delta_r2_pp_hi
fig, ax = plt.subplots(2, 4, figsize=(FULL_W, 3.5), gridspec_kw={"width_ratios": [1.15, 1, 1, 1]})
y = np.arange(len(order))
rows = [("2021–2025", g, "2021-2025"), ("2026, held out", g26, "2026")]
cols = [("Trees", "norm"), ("Trees", "bps"), ("OLS", "norm"), ("OLS", "bps")]
for r, (rlab, src, smp) in enumerate(rows):
    for k, (model, scale) in enumerate(cols):
        a = ax[r, k]
        for j, (t, lab, fc) in enumerate([("cs", "spot leg", SPOT), ("cp", "perpetual leg", PERP)]):
            v, lo, hi = tree(src, f"Y_{t}_{scale}") if model == "Trees" else ols(smp, t, scale)
            a.barh(y + (j - 0.5) * 0.36, v, height=0.34, color=fc, label=lab, xerr=[v - lo, hi - v], error_kw=dict(lw=0.6, capsize=1.2))
        a.set_yticks(y); a.set_yticklabels([names[x] for x in order] if k == 0 else [], fontsize=8)
        a.invert_yaxis(); a.axvline(0, color=BLACK, lw=0.5); a.tick_params(axis="x", labelsize=7.5)
        if r == 1: a.set_xlabel("$R^2$ lost (pp)", fontsize=8)
        if r == 0: a.set_title(model + ", " + ("normalized" if scale == "norm" else "bp"), fontsize=7.5, pad=11)
        panel_label(a, "(" + "abcdefgh"[4 * r + k] + ")", x=0.0)
ax[0, 0].legend(loc="lower right", fontsize=7.5, handlelength=1.2, borderaxespad=0.2)
ax[0, 0].set_ylabel("2021–2025", fontsize=8, fontweight="bold", labelpad=44)
ax[1, 0].set_ylabel("2026, held out", fontsize=8, fontweight="bold", labelpad=44)
fig.tight_layout(h_pad=1.2, w_pad=0.6)
save(fig, "fig_models")
