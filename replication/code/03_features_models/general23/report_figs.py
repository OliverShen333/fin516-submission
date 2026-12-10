"""report_figs.py — house figure style + four reusable figure functions.

Copy this file next to your build script. Typical use:

    import report_figs as rf
    rf.save_all(lambda T, mob: rf.small_multiples(T, mob, panels, series, xlabels), 'F01', 'figures/')

save_all draws every figure four times: desktop/phone x light/dark, named
F01.png  F01-dark.png  F01-m.png  F01-m-dark.png   (matches pic() in report_kit.py).

Figure functions take (T, mob) and return a matplotlib Figure:
    small_multiples   one metric per panel across categories (periods), highlight band, 2-4 series
    monthly_curve     monthly series + 3-month moving average + tolerance band around each period mean + grade chips
    bar_breakdown     grouped bars with 95% whiskers (decomposition / comparison)
    schematic         small diagram for definition cards: boxes + arrows, or a toy scatter/bar via your own ax function
Meaning of colour is fixed per report: define SERIES colours once (spot=blue, perp=orange, combined=grey).
"""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
from pathlib import Path
import textwrap
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, FancyBboxPatch
from matplotlib.lines import Line2D

HERE = Path(__file__).parent
DPI = 150
LAYOUTS = {'desktop': dict(fs=1.0, suffix='', mobile=False), 'mobile': dict(fs=1.5, suffix='-m', mobile=True)}

# Colour tokens. Meaning is fixed: a1/a2 are the two compared series, comb is the pooled/neutral series,
# g_* are the three stability grades, band is the shaded special period, tol is the tolerance band alpha base.
THEMES = {
    'light': dict(surface='#fcfcfb', ink='#1f1f1d', ink2='#52514e', muted='#7a7974', grid='#e4e3de', band='#efede7',
                  a1='#2a78d6', a2='#eb6834', comb='#52514e', accent='#6250d6', soft='#f4f3ef',
                  g_steady='#2a9d8f', g_mod='#e0a526', g_vol='#d64545', g_na='#d9d7d0'),
    'dark': dict(surface='#1a1a19', ink='#f0efec', ink2='#c3c2b7', muted='#9a998f', grid='#2f2f2c', band='#262624',
                 a1='#3987e5', a2='#d95926', comb='#c3c2b7', accent='#9085e9', soft='#222220',
                 g_steady='#3bb3a4', g_mod='#c9972a', g_vol='#e06060', g_na='#3a3a37'),
}
GRADE_KEY = {'steady': ('S', 'g_steady'), 'moderate': ('M', 'g_mod'), 'volatile': ('V', 'g_vol'), 'single': ('P1', 'g_na')}


def apply_theme(theme, mob):
    """Load the .mplstyle for the theme, then scale fonts by the layout factor. Returns (T, k)."""
    plt.style.use(HERE / 'mpl' / f'report-{theme}.mplstyle')
    k = LAYOUTS['mobile' if mob else 'desktop']['fs']
    for key, base in [('font.size', 9), ('axes.titlesize', 10), ('axes.labelsize', 9), ('xtick.labelsize', 8.5),
                      ('ytick.labelsize', 8.5), ('legend.fontsize', 8.5)]:
        plt.rcParams[key] = base * k
    return THEMES[theme], k


def save_all(make, name, outdir):
    """make(T, mob) -> Figure. Writes the four variants into outdir."""
    outdir = Path(outdir); outdir.mkdir(parents=True, exist_ok=True)
    for lname, L in LAYOUTS.items():
        for theme in ('light', 'dark'):
            T, _ = apply_theme(theme, L['mobile'])
            fig = make(T, L['mobile'])
            p = outdir / f"{name}{L['suffix']}{'-dark' if theme == 'dark' else ''}.png"
            fig.savefig(p, dpi=DPI, bbox_inches='tight', pad_inches=.12)
            plt.close(fig)
            print('FIG', p.name)


# ------------------------------------------------------------------ small helpers
def hgrid(ax, T, axis='y'):
    ax.grid(axis=axis, color=T['grid'], lw=.7, zorder=0)
    ax.set_axisbelow(True)


def footnote(fig, mob, y, text, T, k):
    """Source/sample note under the figure; wrapped on phone so it never widens the canvas."""
    if mob:
        text = textwrap.fill(text, 58)
    fig.text(.5, y, text, ha='center', va='top' if mob else 'baseline', fontsize=7.8 * k, color=T['muted'])


def legend_below(fig, handles, mob, T, ncol_desktop=4, y_desktop=-.06, y_mobile=-.045):
    """Legend outside the axes, centred under the figure; two columns on phone."""
    fig.legend(handles=handles, loc='lower center', ncol=2 if mob else ncol_desktop, frameon=False,
               bbox_to_anchor=(.5, y_mobile if mob else y_desktop))


# ------------------------------------------------------------------ 1. small multiples
def small_multiples(T, mob, panels, series, xlabels, highlight=None, refs=None, title_note=None):
    """panels: [(title, column, factor)]; series: [(label, colour_key, DataFrame indexed by xlabels)];
    highlight: index of the category to shade (grey band); refs: {column: (y, text)} dotted reference lines.
    Layout: 2x3 desktop (10.4x5.9 in), 3x2 phone (6.4x9.3 in). One metric per panel, same x axis everywhere."""
    k = LAYOUTS['mobile' if mob else 'desktop']['fs']
    n = len(panels)
    rows, cols = (3, 2) if mob else (2, 3)
    fig, axs = plt.subplots(rows, cols, figsize=(6.4, 9.3) if mob else (10.4, 5.9))
    axs = np.ravel(axs); x = np.arange(len(xlabels))
    for ax, (ttl, col, f) in zip(axs, panels):
        hgrid(ax, T)
        if highlight is not None:
            ax.axvspan(highlight - .5, highlight + .5, color=T['band'], zorder=0, lw=0)
        for lab, ck, df in series:
            ax.plot(x, df.loc[xlabels, col].to_numpy() * f, color=T[ck], lw=2, marker='o', ms=5, zorder=3)
        if refs and col in refs:
            y, txt = refs[col]
            ax.axhline(y, color=T['muted'], lw=1, ls=':')
            ax.text(x[-1] + .35, y, txt, fontsize=7.5 * k, color=T['muted'], ha='right', va='bottom')
        ax.set_title(textwrap.fill(ttl, 20) if mob else ttl)   # phone: wrap long panel titles, or they widen the canvas
        ax.set_xticks(x); ax.set_xticklabels(xlabels); ax.set_xlim(-.4, x[-1] + .4)
    for ax in axs[n:]:
        ax.axis('off')
    legend_below(fig, [Line2D([], [], color=T[ck], lw=2, marker='o', label=lab) for lab, ck, _ in series], mob, T,
                 ncol_desktop=len(series))
    if title_note:
        footnote(fig, mob, -.075 if mob else -.11, title_note, T, k)
    fig.tight_layout(h_pad=1.8, w_pad=1.4)
    return fig


# ------------------------------------------------------------------ 2. monthly curve with tolerance band
def monthly_curve(T, mob, rows, tol=.05, ylim=(-.12, .62), special=None, note_text=None):
    """rows: list of panels, each dict(title, colour_key, df, summary)
         df:      columns t (Timestamp), value, rolling_3month, eligible (bool), period
         summary: DataFrame indexed by period with columns mean, grade in {'steady','moderate','volatile','single'}
       special:   (start, end) Timestamps for the grey band (the special period).
       Drawing rules: thin line + dots = monthly value; thick line = 3-month moving average (gaps stay gaps);
       shaded band = period mean +/- tol; dotted line = period mean; chip S/M/V on top = grade;
       hollow dot = small-sample month; zero line grey. Same y-limits on every panel.
       Desktop: one column of panels 11 in wide; phone: panels stacked, 6.4 in wide."""
    k = LAYOUTS['mobile' if mob else 'desktop']['fs']
    n = len(rows)
    fig, axs = plt.subplots(n, 1, figsize=(6.4, 2.45 * n + .6) if mob else (11, 2.3 * n + .6), sharex=True, sharey=True)
    axs = np.atleast_1d(axs)
    for ax, r in zip(axs, rows):
        c = T[r['colour_key']]; s = r['df'].sort_values('t'); sm = r['summary']
        ok = s[s.eligible]; lo = s[~s.eligible]
        ax.plot(ok.t, ok.value, color=c, lw=1, alpha=.55, marker='o', ms=3.2 if mob else 2.8, zorder=3)
        ax.scatter(lo.t, lo.value, s=22, facecolor=T['surface'], edgecolor=c, lw=1, zorder=4)
        ax.plot(s.t, s.rolling_3month, color=c, lw=2.6, zorder=5)
        for p, sp in s.groupby('period'):
            a, b = sp.t.min() - pd.Timedelta(days=15), sp.t.max() + pd.Timedelta(days=15)
            m = float(sm.loc[p, 'mean']); g = sm.loc[p, 'grade']
            ax.fill_between([a, b], [m - tol] * 2, [m + tol] * 2, color=c, alpha=.14, lw=0, zorder=1)
            ax.plot([a, b], [m] * 2, color=c, lw=.8, ls=':', zorder=2)
            chip, key = GRADE_KEY[g]
            ax.text(a + (b - a) / 2, ylim[1] - .02, chip, ha='center', va='top', fontsize=8.6 * k, fontweight='bold',
                    color=T['surface'] if g != 'single' else T['ink2'], bbox=dict(boxstyle='round,pad=0.18', fc=T[key], ec='none'))
        if special:
            ax.axvspan(special[0], special[1], color=T['band'], zorder=0, lw=0)
        ax.axhline(0, color=T['muted'], lw=.8)
        ax.set_ylim(*ylim); hgrid(ax, T); ax.set_title(r['title'])
    years = sorted({t.year for r in rows for t in r['df'].t})
    axs[-1].set_xticks([pd.Timestamp(f'{y}-01-01') for y in years]); axs[-1].set_xticklabels([str(y) for y in years])
    h = [Line2D([], [], color=T['ink2'], lw=1, marker='o', ms=3, alpha=.6, label='monthly value'),
         Line2D([], [], color=T['ink2'], lw=2.6, label='3-month moving average'),
         Patch(fc=T['ink2'], alpha=.18, label=f'period mean ± {tol}'), Patch(fc=T['band'], label='special period'),
         Line2D([], [], marker='o', ls='', mfc=T['surface'], mec=T['ink2'], label='small month')]
    fig.legend(handles=h, loc='upper center' if mob else 'lower center', ncol=2 if mob else 5, frameon=False,
               bbox_to_anchor=(.5, -.028 if mob else -.045))
    if note_text:
        # phone legend is 3 rows tall (~0.9 in): place the note below it by inches, never by a fixed fraction
        footnote(fig, mob, (-.028 - .95 / fig.get_figheight()) if mob else -.095, note_text, T, k)
    fig.tight_layout(h_pad=1.2)
    return fig


# ------------------------------------------------------------------ 3. grouped bars with whiskers
def bar_breakdown(T, mob, categories, groups, ylabel='', highlight=None, note_text=None, zero_line=True):
    """groups: [(label, colour_key, values, lo, hi)] (lo/hi may be None). Bars dodge within each category;
    whiskers are 95% intervals from the upstream table (never invented). Phone: same chart, taller."""
    k = LAYOUTS['mobile' if mob else 'desktop']['fs']
    fig, ax = plt.subplots(figsize=(6.4, 5.2) if mob else (10.4, 4.3))
    hgrid(ax, T)
    if highlight is not None:
        ax.axvspan(highlight - .5, highlight + .5, color=T['band'], zorder=0, lw=0)
    ng = len(groups); w = .72 / ng; x0 = np.arange(len(categories))
    for i, (lab, ck, v, lo, hi) in enumerate(groups):
        xs = x0 + (i - (ng - 1) / 2) * w
        v = np.asarray(v, float)
        ax.bar(xs, v, w * .92, color=T[ck], zorder=3)
        if lo is not None:
            ax.errorbar(xs, v, yerr=[v - np.asarray(lo), np.asarray(hi) - v], fmt='none', ecolor=T['ink2'], elinewidth=1, capsize=2, zorder=4)
    if zero_line:
        ax.axhline(0, color=T['muted'], lw=.8)
    ax.set_xticks(x0); ax.set_xticklabels(categories); ax.set_ylabel(ylabel)
    legend_below(fig, [Patch(fc=T[ck], label=lab) for lab, ck, *_ in groups], mob, T, ncol_desktop=ng, y_desktop=-.04, y_mobile=-.04)
    if note_text:
        footnote(fig, mob, -.085 if mob else -.11, note_text, T, k)
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------ 4. schematic mini figure (definition cards)
def schematic(T, mob, draw_fn, title, size=(3.4, 2.75)):
    """Small card illustration. draw_fn(ax, T, k) draws a toy example (10 points, a two-bar error cut, a flow of boxes...).
    Always: 3.4 x 2.75 in, bold left title, one bold numeric result line inside the axes (top-left)."""
    k = 1.12 if mob else 1.0
    plt.rcParams.update({'font.size': 8.6 * k, 'xtick.labelsize': 8 * k, 'ytick.labelsize': 8 * k,
                         'axes.titlesize': 9.4 * k, 'axes.labelsize': 8.4 * k})
    fig, ax = plt.subplots(figsize=size)
    draw_fn(ax, T, k); ax.set_title(title)
    fig.tight_layout()
    return fig


def flow_boxes(ax, T, k, boxes, arrows):
    """boxes: [(x, y, w, h, text, colour_key)] in a 0..1 axes; arrows: [((x0,y0),(x1,y1))]. For schematic()."""
    ax.axis('off'); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    for x, y, w, h, txt, ck in boxes:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.01,rounding_size=0.03', fc=T['soft'], ec=T[ck], lw=1.6))
        ax.text(x + w / 2, y + h / 2, txt, ha='center', va='center', fontsize=8 * k, color=T['ink'])
    for a, b in arrows:
        ax.annotate('', xy=b, xytext=a, arrowprops=dict(arrowstyle='->', color=T['muted'], lw=1.2))
