"""Monthly IC of OLS and the trees by price leg and scale, h=5, January 2021 - November 2026 (complete calendar months).
Source: results/2026-12-08_leg_data/tables/monthly_legs_wide.csv."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import pandas as pd, numpy as np
from figstyle import apply, save, RESULTS, FULL_W, panel_label, plt
apply()
m = pd.read_csv(RESULTS / "2026-12-08_leg_data/tables/monthly_legs_wide.csv"); m["t"] = pd.to_datetime(m.month + "-15")
fig, ax = plt.subplots(2, 2, figsize=(FULL_W, 2.9), sharex=True)
rows = [("spot_leg", "Spot leg"), ("perp_leg", "Perpetual leg")]; cols = [("bps", "bp scale"), ("norm", "normalized scale")]
for i, (leg, ln) in enumerate(rows):
    for j, (sc, sn) in enumerate(cols):
        a = ax[i, j]
        for mod, st, c, lab in [("O23", "--", "0.45", "OLS"), ("T23", "-", "C0", "Trees")]:
            d = m[(m.model == mod) & (m.scale == sc)].sort_values("t")
            if mod == "T23": a.fill_between(d.t, d[f"{leg}_ic_lo"], d[f"{leg}_ic_hi"], color=c, alpha=0.18, lw=0)
            a.plot(d.t, d[f"{leg}_ic"], st, color=c, lw=1.1, label=lab)
        a.axvspan(pd.Timestamp("2022-07-08"), pd.Timestamp("2023-03-21"), color="0.85", lw=0)
        a.axvspan(pd.Timestamp("2026-01-01"), pd.Timestamp("2026-11-30"), color="C0", alpha=0.12, lw=0)
        a.set_title(f"{ln}, {sn}", loc="left", fontsize=8); a.set_ylim(bottom=min(0, a.get_ylim()[0]))
        if j == 0: a.set_ylabel("Monthly IC")
h_, l_ = ax[0, 0].get_legend_handles_labels()
fig.legend(h_, l_, frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.02))
for a, s in zip(ax.flat, "abcd"): panel_label(a, f"({s})", x=-0.015)
fig.tight_layout(rect=(0, 0, 1, 0.94)); save(fig, "fig_monthly_legs")
