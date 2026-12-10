"""Build the funding description table from the append-only p81 ledger rows."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import csv
from pathlib import Path

PAPER = _fin_config.PAPER_DIR
rows = {r['id']: r for r in csv.DictReader((PAPER / 'ledger/ledger.csv').open())}
metrics = ('n', 'days', 'mean', 'median', 'q10', 'q90')
out = [r'\begin{table}[htbp]', r'\centering',
       r'\caption{Settled BTCUSDT perpetual funding rates by period.}',
       r'\label{tab:funding-stats}', r'\begin{tabular}{lrrrrrr}', r'\toprule',
       r'Period & Settlements & Days & Mean & Median & 10th pct. & 90th pct. \\',
       r'\midrule']
for period, label in [('P1', 'P1 (before)'), ('P2', 'P2 (zero-fee window)'),
                      ('P3', 'P3 (after)'), ('2026', '2026 (Jan.--Nov.)')]:
    ids = [f'p81.funding.{period}.{m}' for m in metrics]
    for rid in ids:
        assert rid in rows and rows[rid]['status'] == 'current', rid
    out.append(label + ' & ' + ' & '.join(r'\num{' + rid + '}' for rid in ids) + r'\\')
out += [r'\bottomrule', r'\end{tabular}', r'\par\smallskip',
        r'\begin{minipage}{0.96\linewidth}\footnotesize',
        r'Rates are in basis points per eight-hour settlement (raw rate $\times 10{,}000$). '
        r'Each settlement receives equal weight; days count distinct UTC settlement dates. '
        r'P1: 2021-01-01--2022-07-07; P2: 2022-07-08--2023-03-21; '
        r'P3: 2023-03-22--2025-12-31; 2026: January--November only. '
        r'The P2 boundary uses midnight UTC, matching the data table. '
        r'Quantiles use linear interpolation. These are settled rates, not forecasts.',
        r'\end{minipage}', r'\end{table}']
target = PAPER / 'tables/tab_funding_stats.tex'
target.write_text('\n'.join(out) + '\n')
print('wrote', target)
