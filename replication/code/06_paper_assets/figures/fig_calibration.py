"""Pooled forecast-bin calibration of the delayed trees and OLS (h=5, one-second entry delay, simple-return target).
Source: results/2026-12-05_delay23_monthly/tables/calibration_bins.csv (target == simple, models T23 = Trees, O23 = OLS); ledger ids p47.cal.*."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import pandas as pd
from figstyle import *
apply()
c = pd.read_csv(RESULTS / "2026-12-05_delay23_monthly/tables/calibration_bins.csv")
c = c[(c.h == 5) & (c.target == "simple")]
fig, ax = plt.subplots(1, 2, figsize=(FULL_W, 2.4), sharex=True, sharey=True)
for a, (m, nm) in zip(ax, [("T23", "Trees"), ("O23", "OLS")]):
    b = c[c.model == m].sort_values("bin")
    a.errorbar(b.mean_x, b.mean_actual, yerr=[b.mean_actual - b.actual_lo, b.actual_hi - b.mean_actual], fmt="o", ms=3, lw=.8, color="C0" if m == "T23" else "0.45")
    a.plot([0, 0.9], [0, 0.9], "k--", lw=.7)
    a.set_title(nm, fontsize=8); a.set_xlabel("Mean forecast in bin (bp)")
ax[0].set_ylabel("Mean realized gross return (bp)")
panel_label(ax[0], "(a)"); panel_label(ax[1], "(b)")
fig.tight_layout(); save(fig, "fig_calibration")
