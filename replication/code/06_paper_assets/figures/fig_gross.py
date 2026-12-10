"""Figure 6: gross return of the delayed tree strategy against four-fill taker costs.
Source: results/2026-12-05_delay23/tables/summary.csv (model T23_delay, h=5, L=1, thresholds 1 and 2 bp; ledger p47.g.T.*)
and cost_scenarios.csv (ledger p47.cost.*). Filled bars: n >= 1,000; open bars: 30 <= n < 1,000 (disclosed, not evidence);
cells with n < 30 are not drawn. Whiskers: 95% day-block intervals (pointwise)."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import pandas as pd, numpy as np
from figstyle import *
apply()
S = pd.read_csv(RESULTS / "2026-12-05_delay23/tables/summary.csv")
S = S[(S.model == "T23_delay") & (S.h == 5) & (S.L == 1)]
C = pd.read_csv(RESULTS / "2026-12-05_delay23/tables/cost_scenarios.csv").set_index("scenario").cost_bp
seg = [("early_conditional", "2021\n(early)"), ("pre_zero_documented", "Dec 2021\n–Jul 2022"), ("zero_fee", "Zero-fee\nwindow"),
       ("post_zero_documented", "Mar–May\n2023"), ("later_unknown", "Jun 2023\nonward")]
yrs = [(str(y), str(y)) for y in range(2021, 2026)] + [("2026", "2026\n(held out)")]
T26 = pd.read_csv(RESULTS / "2026-12-06_oos2026_run/tables/trading_drill.csv")
T26 = T26[(T26.scope == "pooled") & (T26.month == "ALL") & (T26.h == 5) & (T26.L == 1) & (T26.model == "T23") & (T26.scenario == "gross")]
fig, ax = plt.subplots(1, 2, figsize=(FULL_W, 1.85), gridspec_kw={"width_ratios": [1.1, 1]}, sharey=True)
def panel(a, gt, groups, title):
    x = np.arange(len(groups))
    for j, th in enumerate([1, 2]):
        for i, (g, lab) in enumerate(groups):
            if g == "2026":
                q = T26[T26.theta.astype(str) == str(th)]
                n = int(q.n.iloc[0]) if len(q) else 0
                if n >= 30:
                    r = pd.Series(dict(mean_g=float(q['mean'].iloc[0]), mean_ci_lo=float(q.mean_lo.iloc[0]), mean_ci_hi=float(q.mean_hi.iloc[0]), n=n))
            else:
                r = S[(S.group_type == gt) & (S.group == g) & (S.theta == str(th))].iloc[0]
                n = int(r.n)
            if n < 30: 
                a.text(i + (j - 0.5) * 0.38, 0.115, "n=%d" % n, ha="center", va="bottom", fontsize=6.5, rotation=90); continue
            full = n >= 1000
            a.bar(i + (j - 0.5) * 0.38, r.mean_g - 0.1, bottom=0.1, width=0.36, color=(DARK if j == 0 else MID), alpha=1.0 if full else 0.35, yerr=[[max(r.mean_g - max(r.mean_ci_lo, 0.1), 0)], [r.mean_ci_hi - r.mean_g]], error_kw=dict(lw=0.6, capsize=1.5))
    a.set_xticks(x); a.set_xticklabels([l for _, l in groups], fontsize=7); a.set_title(title.split(") ",1)[-1] if title.startswith("(") else title, fontsize=8); panel_label(a, "(a)" if title.startswith("(a)") else "(b)")
    a.set_yscale("log"); a.set_ylim(0.1, 40); a.set_yticks([0.1, 0.3, 1, 3, 10, 30]); a.set_yticklabels(["0.1", "0.3", "1", "3", "10", "30"]); a.yaxis.set_minor_locator(plt.NullLocator())
    a.grid(axis="y", color="0.9", lw=0.4, zorder=0); a.set_axisbelow(True)
panel(ax[0], "fee_segment", seg, "(a) By fee segment")
panel(ax[1], "year", yrs, "(b) By year")
# cost lines: zero-fee costs only over the zero-fee segment in (a), full width in (b)
for k, (lab, v, ls) in enumerate([("28 bp retail, outside window", C["retail_outside"], "-"), ("11.4 bp top VIP, outside window", C["VIP9_outside"], "-"),
                                  ("8 bp retail, zero-fee window", C["retail_zero"], "--"), ("3.4 bp top VIP, zero-fee window", C["VIP9_zero"], "--")]):
    zero = "zero-fee" in lab
    x0, x1 = (1.55, 2.45) if zero else (-0.5, 4.5)
    ax[0].plot([x0, x1] if zero else [x0, 1.45], [v, v], color=BLACK, ls=ls, lw=0.9)
    if not zero: ax[0].plot([2.55, 4.5], [v, v], color=BLACK, ls=ls, lw=0.9)
    ax[1].plot([-0.5, 5.5], [v, v], color=BLACK, ls=ls, lw=0.9)
ax[1].set_xlim(-0.5, 7.0)
for v, dy in [(C["retail_outside"], 0), (C["VIP9_outside"], 2.5), (C["retail_zero"], -2.5), (C["VIP9_zero"], 0)]:
    ax[1].annotate(f"{v:g} bp", (5.6, v), xytext=(0, dy), textcoords="offset points", fontsize=6.5, va="center", annotation_clip=False)
ax[0].set_ylabel("Gross mean (bp)")
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
h = [Patch(fc=DARK, label="gross mean, forecast $\\geq$ 1 bp"), Patch(fc=MID, label="gross mean, forecast $\\geq$ 2 bp"),
     Patch(fc="0.6", alpha=0.45, label="fewer than 1,000 events (lighter bars, disclosed only)"),
     Line2D([], [], color=BLACK, ls="-", lw=0.9, label="28 bp retail / 11.4 bp top VIP, outside zero-fee window"),
     Line2D([], [], color=BLACK, ls="--", lw=0.9, label="8 bp retail / 3.4 bp top VIP, inside zero-fee window")]
fig.legend(handles=h, loc="lower center", ncol=2, fontsize=7, bbox_to_anchor=(0.5, -0.16))
fig.tight_layout(rect=(0, 0.17, 1, 1)); save(fig, "fig_gross")
