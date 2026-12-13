# Raw archives and data producers

Inputs are read-only Binance BTCUSDT aggregate-trade and funding ZIPs. Set
`FIN516_RAW_DIR` (or `FIN516_RAW_ROOT`) to the directory containing `binance/`;
set data, result and work roots to this run's writable locations. The
reproduction adapter does not download archives or read historical caches.

The [data stage stage contract](../../pipeline/data_events_features.md) gives exact commands, schemas,
dependencies, resource requests and bounded validation evidence. The launcher
adapter is `run_stage.py`. All numerical commands run inside Slurm.

The stage includes raw inventory/checksums, daily raw-record counts,
one-second prices, independent settled funding and summary statistics,
unique catalogue summaries, raw-derived overview tables, fee scenarios from
versioned documentary inputs, and the complete data-summary producers. Event
and signal computation is under `../02_events/legacy`.

November 2026 spot can use a complete set of daily ZIPs when its monthly ZIP
is absent. The supplied 2026 receipts distinguish physical archives from
logical market-month inputs. Fee inputs are versioned exchange evidence and
explicit scenario assumptions; raw trades cannot identify historical fees.

The bounded raw-to-signal prefix, generated boundary fixtures and funding/fee
arithmetic have been tested. A complete 83-month rebuild, real 2026 extension,
and independent blank-environment acceptance remain integration requirements.
