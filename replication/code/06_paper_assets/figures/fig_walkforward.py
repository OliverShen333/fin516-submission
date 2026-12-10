"""Walk-forward schematic: for forecast month m, the 12-month window (10 months to fit, 2 to select) with purges, then the window rolls one month."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
from figstyle import *
from matplotlib.patches import Rectangle
apply()
fig, ax = plt.subplots(figsize=(FULL_W, 1.5))
months = 16
def row(y, shift, lab):
    ax.add_patch(Rectangle((shift, y), 10, 0.55, fc="C0", ec="white", lw=0.8))
    ax.add_patch(Rectangle((shift + 10, y), 2, 0.55, fc="C1", ec="white", lw=0.8))
    ax.add_patch(Rectangle((shift + 12, y), 1, 0.55, fc="C2", ec="white", lw=0.8))
    ax.text(-0.3, y + 0.27, lab, ha="right", va="center", fontsize=7.5)
    for x in (shift + 10, shift + 12):
        ax.plot([x, x], [y - 0.06, y + 0.61], color="k", lw=0.6, ls=":")
row(1.0, 0, "Forecast month $m$")
row(0.15, 1, "Forecast month $m+1$")
ax.text(5, 1.68, "fit candidates, preprocessing estimated here (10 months)", ha="center", fontsize=6.8)
ax.text(11, 1.68, "select (2)", ha="center", fontsize=6.8)
ax.text(12.5, 1.68, "forecast", ha="center", fontsize=6.8)
ax.text(11, -0.3, "dotted lines: purge of 3,600 seconds; the chosen model is refitted on all 12 months", ha="right", fontsize=6.6)
ax.set_xlim(-0.2, 14.6); ax.set_ylim(-0.5, 1.95); ax.axis("off")
fig.tight_layout(); save(fig, "fig_walkforward")
