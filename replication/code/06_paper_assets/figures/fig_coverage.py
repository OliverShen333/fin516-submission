"""Share of seconds with both VWAPs, by month, 2020-2026 (2026 added after the owner unsealed it). Source: results/2026-12-06_data_summary/monthly_coverage.csv"""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import pandas as pd
from figstyle import *
apply()
d = pd.concat([pd.read_csv(RESULTS / "2026-12-06_data_summary/monthly_coverage.csv"), pd.read_csv(RESULTS / "2026-12-06_data_summary/monthly_coverage_2026.csv")])
t = pd.to_datetime(d.month + "-15")
fig, ax = plt.subplots(figsize=(FULL_W, 1.8))
ax.axvspan(pd.Timestamp("2022-07-08"), pd.Timestamp("2023-03-21"), color="0.9", lw=0)
ax.axvspan(pd.Timestamp("2026-01-01"), pd.Timestamp("2026-11-30"), color="#dbe9f6", lw=0)
ax.plot(t, 100 * d.share, color="0.25", marker="o", ms=2.5)
ax.set_ylabel("Seconds with both\nprices (%)"); ax.set_ylim(0, 102)
ax.text(pd.Timestamp("2022-11-20"), 8, "P2", ha="center", fontsize=7.5)
fig.tight_layout(); save(fig, "fig_coverage")
