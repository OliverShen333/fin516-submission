"""Figure 1: predictability by horizon.
Lines: final 23-feature OLS (O23), K5S sample, h = 1, 5, 10, 30, 60
(results/2026-12-05_supp23_horizon_composition/tables/horizon_decay_o23.csv; ledger ids p48.horizon.*).
The earlier 36-feature OLS differs by at most 0.004 in IC (ledger p49.horizon.max_abs_delta_ic)."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import pandas as pd
from figstyle import *
apply()
d = pd.read_csv(RESULTS / "2026-12-05_supp23_horizon_composition/tables/horizon_decay_o23.csv")
hs = [1, 5, 10, 30, 60]
series = [("Y_cs_norm", "spot leg, normalized", SPOT, "-", "o", "full"),
          ("Y_cp_norm", "perpetual leg, normalized", PERP, "-", "s", "full"),
          ("Y_cs_bps", "spot leg, bp", SPOT, "--", "o", "none"),
          ("Y_cp_bps", "perpetual leg, bp", PERP, "--", "s", "none")]
e26 = pd.read_csv(RESULTS / "2026-12-06_referee_pkg2/tables/E_horizon_final23_disambiguation.csv")
e26 = e26[(e26.model == "O23")]
fig, ax = plt.subplots(1, 2, figsize=(FULL_W, 2.5))
for tgt, lab, c, ls, m, fs in series:
    s = d[d.target == tgt].set_index("horizon").loc[hs]
    mf = c if fs == "full" else "white"
    ax[0].plot(hs, 100 * s.r2_train, color=c, ls=ls, marker=m, mfc=mf, label=lab)
    ax[1].plot(hs, s.ic, color=c, ls=ls, marker=m, mfc=mf, label=lab)
    q = e26[e26.target == tgt].set_index("horizon").loc[hs]
    ax[0].plot(hs, 100 * q.r2_train, color=c, ls=ls, marker=m, mfc=mf, alpha=0.35, lw=2.4, ms=6)
    ax[1].plot(hs, q.ic, color=c, ls=ls, marker=m, mfc=mf, alpha=0.35, lw=2.4, ms=6)
for a, yl in zip(ax, ["$R^2$ (%)", "Pooled IC"]):
    a.set_xscale("log"); a.set_xticks(hs); a.set_xticklabels(hs); a.set_xlabel("Horizon $h$ (seconds)"); a.set_ylabel(yl)
    a.minorticks_off(); a.set_ylim(bottom=0)
panel_label(ax[0], "(a)"); panel_label(ax[1], "(b)")
from matplotlib.lines import Line2D
hh, ll = ax[0].get_legend_handles_labels(); hh.append(Line2D([], [], color="0.5", lw=2.4, alpha=0.5)); ll.append("2026 (held out)")
fig.legend(hh, ll, loc="lower center", ncol=3, fontsize=7, frameon=False, bbox_to_anchor=(0.5, 0.0))
fig.tight_layout(rect=(0, 0.16, 1, 1))
save(fig, "fig_horizon")
