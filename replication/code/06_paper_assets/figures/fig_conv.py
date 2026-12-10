"""F6: repair contributions by period, h=5. Box plot of the event-level ratios F_i/D_i (follower) and L_i/D_i (leader):
box = quartiles, line = median, whiskers = 5th and 95th percentiles, diamond = ratio of sums (sum F / sum D).
Source: results/2026-12-06_ratio_robust/tables/r_quantiles.csv and ratio_robust.csv."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import pandas as pd, numpy as np
from figstyle import *
apply()
T = RESULTS / "2026-12-06_ratio_robust/tables"
q = pd.read_csv(T / "r_quantiles.csv"); rr = pd.read_csv(T / "ratio_robust.csv")
periods = ["P1", "P2", "P3a", "P3b", "P3c", "2026"]
fig, ax = plt.subplots(1, 2, figsize=(FULL_W, 2.5), sharey=True)
x = np.arange(len(periods)); YL = (-8, 9)
for a, drv, tt in zip(ax, ["perp_dominant", "spot_dominant"], ["Perpetual-led events", "Spot-led events"]):
    for j, (role, lab, fc) in enumerate([("F", "Follower", FOLLOW), ("L", "Leader", LEAD)]):
        stats, sums = [], []
        for per in periods:
            r = q[(q.period == per) & (q.driver == drv) & (q.role == role)].iloc[0]
            stats.append(dict(med=r.r_p50, q1=r.r_p25, q3=r.r_p75, whislo=r.r_p5, whishi=r.r_p95, fliers=[]))
            sums.append(rr[(rr.period == per) & (rr.driver == drv) & (rr.role == role)].iloc[0].sum_ratio)
        pos = x + (j - 0.5) * 0.38
        bp = a.bxp(stats, positions=pos, widths=0.32, patch_artist=True, showfliers=False, manage_ticks=False,
                   medianprops=dict(color=BLACK, lw=1.0), whiskerprops=dict(lw=0.6), capprops=dict(lw=0.6), boxprops=dict(lw=0.6))
        for b in bp["boxes"]:
            b.set_facecolor(fc); b.set_alpha(0.75)
            if role == "L": b.set_hatch("////"); b.set_edgecolor(BLACK)
        a.plot(pos, sums, "D", ms=3.5, mfc="white", mec=BLACK, mew=0.7, ls="none", zorder=5)
        a.add_patch(plt.Rectangle((0, 0), 0, 0, facecolor=fc, alpha=0.75, label=lab, hatch="////" if role == "L" else None, edgecolor=BLACK, lw=0.6))
    a.axhline(0, color=BLACK, lw=0.5); a.axhline(1, color=BLACK, lw=0.5, ls=":")
    a.set_xticks(x); a.set_xticklabels(periods); a.set_title(tt, fontsize=8); a.set_ylim(*YL)
    a.axvline(4.5, color="0.6", lw=0.8, ls="--")
    a.set_yscale("symlog", linthresh=1, linscale=1.0, subs=[]); a.set_ylim(*YL)
    tk = [-8, -4, -2, -1, -0.5, 0, 0.5, 1, 2, 4, 8]
    a.set_yticks(tk); a.set_yticklabels([("%g" % k) for k in tk], fontsize=6.5); a.yaxis.set_minor_locator(plt.NullLocator())
    a.grid(axis="y", color="0.88", lw=0.4, zorder=0); a.set_axisbelow(True)
ax[0].set_ylabel("Share of gap $D$ (event-level)")
h, l = ax[0].get_legend_handles_labels()
h.append(plt.Line2D([], [], marker="D", ms=3.5, mfc="white", mec=BLACK, ls="none")); l.append("ratio of sums")
fig.legend(h, l, loc="upper center", fontsize=7, ncol=3, handlelength=1.2, columnspacing=1.5, frameon=False, bbox_to_anchor=(0.5, 1.0))
panel_label(ax[0], "(a)"); panel_label(ax[1], "(b)")
fig.tight_layout(rect=(0, 0, 1, 0.93)); save(fig, "fig_conv")
