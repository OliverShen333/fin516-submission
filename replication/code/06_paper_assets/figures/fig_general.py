"""Figure 7: IC against the standardized deviation |z| for the general tree (trained on all qualified seconds), the event-trained tree
applied to all seconds, and the general MLP. h=5, bp, repair-direction legs, 2021-2025.
Sources: results/2026-12-05_general23/tables/headline_wide.csv (models T1, T3) and results/2026-12-05_gmlp23/tables/mlp_vs_t1.csv (MLP, metric ic);
ledger ids p47.z.*."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import pandas as pd, numpy as np
from figstyle import *
apply()
W = pd.read_csv(RESULTS / "2026-12-05_general23/tables/headline_wide.csv")
W = W[(W.period == "ALL") & (W.horizon == 5) & (W.scale == "bps") & (W.subset == "grid5") & (W.axis == "zc")]
D26 = pd.read_csv(RESULTS / "2026-12-06_referee_pkg2/tables/D_general_2026.csv")
M = pd.read_csv(RESULTS / "2026-12-05_gmlp23/tables/mlp_vs_t1.csv")
M = M[(M.horizon == 5) & (M.scale == "bps") & (M.model == "M1") & (M.subset == "grid5") & (M.axis == "zc") & (M.metric == "ic")]
bins = ["[0,1)", "[1,2)", "[2,3)", "[3,4)", "[4,6)", "[6,inf)"]
lab = ["0–1", "1–2", "2–3", "3–4", "4–6", "$\\geq$6"]
fig, ax = plt.subplots(1, 2, figsize=(FULL_W, 2.0), sharey=True)
x = np.arange(6)
for a, leg, tt in zip(ax, ["cs", "cp"], ["Spot leg", "Perpetual leg"]):
    t1 = W[(W.leg == leg) & (W.model == "T1")].set_index("bin").loc[bins]
    t3 = W[(W.leg == leg) & (W.model == "T3")].set_index("bin").loc[bins]
    m1 = M[M.leg == leg].set_index("bin").loc[bins]
    a.axvspan(3.5, 5.5, color="0.9", lw=0)
    a.fill_between(x, t1.ic_lo, t1.ic_hi, color=TREE, alpha=0.12, lw=0)
    a.plot(x, t1.ic, color=TREE, marker="o", label="General tree")
    a.plot(x, m1.mlp, color=NNC, ls=":", marker="^", mfc="white", label="General MLP")
    a.plot(x, t3.ic, color="C1", ls="--", marker="s", ms=3.4, label="Event-trained tree")
    for mod, c, ls, mk in [("T1", TREE, "-", "o"), ("M1", NNC, ":", "^"), ("T3", "C1", "--", "s")]:
        q = D26[(D26.model == mod) & (D26.leg == leg)].set_index("z_bin").loc[range(6)]
        a.plot(x, q.ic, color=c, ls=ls, marker=mk, alpha=0.35, lw=2.4, ms=6)
    a.set_xticks(x); a.set_xticklabels(lab); a.set_xlabel("Standardized deviation $|z|$"); a.set_title(tt, fontsize=8); panel_label(a, "(a)" if leg == "cs" else "(b)")
    a.text(4.5, 0.02, "event\nregion", ha="center", fontsize=7, color="0.3")
ax[0].set_ylabel("Pooled IC, $h=5$, bp"); ax[0].set_ylim(0, 0.55); from matplotlib.lines import Line2D
hh, ll = ax[0].get_legend_handles_labels(); hh.append(Line2D([], [], color="0.5", lw=2.4, alpha=0.5)); ll.append("2026 (held out, wide light lines)")
fig.legend(hh, ll, loc="lower center", ncol=4, fontsize=6.5, frameon=False, bbox_to_anchor=(0.5, -0.02))
fig.tight_layout(rect=(0, 0.08, 1, 1)); save(fig, "fig_general")
