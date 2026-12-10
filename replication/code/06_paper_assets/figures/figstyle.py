"""Common style for all paper figures: black-and-white safe, vector PDF, 8 pt text."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
PAPER = _fin_config.PAPER_DIR
RESULTS = _fin_config.RESULTS_DIR          # read-only inputs
OUT = PAPER / "figures"                                   # figures written next to the scripts
TABLES = PAPER / "tables"                    # generated .tex tables

FULL_W = 6.5   # text width in inches
HALF_W = 3.1

BLACK, GRAY, LIGHT = "black", "0.45", "0.75"
# Fixed colour semantics (Okabe-Ito): markets, roles, models; contrasts within one figure use dark/light gray.
SPOT, PERP = "C0", "C1"                    # spot / perpetual (default colour cycle)
FOLLOW, LEAD = "C2", "C3"                  # follower leg / leader leg
TREE, OLSC, NNC = "C0", "0.45", "C2"       # trees, OLS, neural network
DARK, MID = "C0", "C1"                    # first / second member of a contrast pair (h=5 vs 1, shared vs refit, theta 1 vs 2)

def apply():
    """Default matplotlib look (sans-serif, full frame, default colour cycle); only sizes and output settings are adjusted for the paper."""
    plt.rcParams.update({
        "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
        "pdf.fonttype": 42, "ps.fonttype": 42, "figure.dpi": 150,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "lines.markersize": 4,
    })

def panel_label(ax, s, x=0.0, y=1.04):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=8.5, fontweight="bold", ha="right", va="bottom")

def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    plt.close(fig)
    print("wrote", OUT / f"{name}.pdf")
