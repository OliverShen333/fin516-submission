"""Figure 5: monthly series with the fee window.
(a, c) results/2026-12-03_regime_events/tables/monthly_panel.csv (perpetual-led share, median D; ledger regime.*).
Shaded: P1 = 2022-07-08 .. 2023-03-21 (monthly points 2022-07 and 2023-03 are mixed months)."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import pandas as pd, numpy as np
from figstyle import *
apply()
m = pd.read_csv(RESULTS / "2026-12-03_regime_events/tables/monthly_panel.csv")
m26 = pd.read_csv(RESULTS / "2026-12-06_referee_pkg2/tables/B_monthly_2026.csv")
m = pd.concat([m[["month", "M1_perp_share", "M2_D_median"]], m26[["month", "M1_perp_share", "M2_D_median"]]], ignore_index=True)
t = pd.to_datetime(m.month + "-15")
fig, ax = plt.subplots(2, 1, figsize=(FULL_W, 1.9), sharex=True)
def shade(a):
    a.axvspan(pd.Timestamp("2022-07-08"), pd.Timestamp("2023-03-21"), color="0.88", lw=0)
    a.axvspan(pd.Timestamp("2026-01-01"), pd.Timestamp("2026-11-30"), color="#dbe9f6", lw=0)
    for d in ["2022-07-08", "2023-03-22", "2024-01-01", "2025-01-01", "2026-01-01"]:
        a.axvline(pd.Timestamp(d), color=GRAY, lw=0.5, ls=":")
for a in ax: shade(a)
ax[0].plot(t, 100 * m.M1_perp_share, color=PERP, marker="o", ms=2.5)
ax[0].set_ylabel("Perp.-led\nshare (%)"); ax[0].set_ylim(0, 100)
ax[1].plot(t, m.M2_D_median, color="0.25", marker="s", ms=2.5); ax[1].set_yscale("log")
ax[1].set_ylabel("Median\n$D$ (bp)"); ax[1].set_yticks([0.5, 1, 2, 3]); ax[1].set_yticklabels(["0.5", "1", "2", "3"]); ax[1].minorticks_off()
for lab_, d in [("P1", "2021-09-01"), ("P2", "2022-11-20"), ("P3a", "2023-08-01"), ("P3b", "2024-07-01"), ("P3c", "2025-07-01"), ("2026", "2026-06-15")]:
    ax[0].text(pd.Timestamp(d), 103, lab_, ha="center", va="bottom", fontsize=7)
panel_label(ax[0], "(a)", y=1.12); panel_label(ax[1], "(b)")
import matplotlib.dates as mdates
ax[1].xaxis.set_major_locator(mdates.YearLocator()); ax[1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
fig.align_ylabels(ax); fig.tight_layout(h_pad=0.5); save(fig, "fig_regime")
