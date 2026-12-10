"""Figure 3: predictive advantage measured by the IC gain (full minus own-lags model with ln D and ln sigma), h = 5, bp, coefficients refitted within each event type.
Source: results/2026-12-08_lead_d_base/tables/lead_d_base.csv (base B1); ledger ids p91.leadD.B1.*"""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import pandas as pd, numpy as np
from matplotlib.colors import TwoSlopeNorm
from figstyle import *
apply()
d = pd.read_csv(RESULTS / "2026-12-08_lead_d_base/tables/lead_d_base.csv")
d = d[d.base == "B1"]
lab = ["P1", "P2", "P3a", "P3b", "P3c", "2026"]
groups = [("perp_dominant", "Perpetual-led"), ("spot_dominant", "Spot-led")]
def row(sub, leg, col):
    return np.array([float(d[(d.event_type == sub) & (d.period == p) & (d.leg == leg)][col].iloc[0]) for p in lab])
fig, ax = plt.subplots(1, 2, figsize=(FULL_W, 2.0), gridspec_kw={"width_ratios": [1.0, 1.3]})
a = ax[0]; M = []; names = []
for sub, gname in groups:
    M.append(row(sub, "spot", "gain")); names.append(f"{gname}:\nperp. lags $\\to$ spot")
    M.append(row(sub, "perp", "gain")); names.append(f"{gname}:\nspot lags $\\to$ perp.")
M = np.array(M)
a.imshow(M, cmap="Blues", vmin=0, vmax=M.max(), aspect="auto")
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        a.text(j, i, f"{M[i, j]:.3f}".replace("-", "\u2212"), ha="center", va="center", fontsize=6.5, color="white" if M[i, j] > 0.55 * M.max() else "black")
a.set_xticks(range(6)); a.set_xticklabels(lab); a.set_yticks(range(4)); a.set_yticklabels(names, fontsize=7)
a.axvline(4.5, color="white", lw=2); a.set_title("IC gain", fontsize=8); panel_label(a, "(a)")
for s in a.spines.values(): s.set_visible(False)
a.tick_params(length=0)
b = ax[1]
D = np.array([row(sub, "spot", "diff_spot_minus_perp") for sub, _ in groups])
lo = np.array([row(sub, "spot", "diff_lo") for sub, _ in groups])
v = max(abs(D).max(), 0.05)
im2 = b.imshow(D, cmap="RdBu_r", norm=TwoSlopeNorm(vcenter=0, vmin=-v, vmax=v), aspect="auto")
for i in range(D.shape[0]):
    for j in range(D.shape[1]):
        c = "white" if abs(D[i, j]) > 0.6 * v else "black"
        b.text(j - (0.06 if lo[i, j] <= 0 else 0), i, f"{D[i, j]:.3f}".replace("-", "\u2212"), ha="center", va="center", fontsize=6.5, color=c)
        if lo[i, j] <= 0:
            b.text(j + 0.40, i - 0.12, "$^\\circ$", ha="center", va="center", fontsize=9, color=c)
b.set_xticks(range(6)); b.set_xticklabels(lab); b.set_yticks(range(2)); b.set_yticklabels([g for _, g in groups], fontsize=7)
b.axvline(4.5, color="white", lw=2); b.set_title("Difference of gains", fontsize=8); panel_label(b, "(b)")
for s in b.spines.values(): s.set_visible(False)
b.tick_params(length=0)
fig.colorbar(im2, ax=b, fraction=0.04, pad=0.02)
fig.tight_layout(); save(fig, "fig_lead_ic")
