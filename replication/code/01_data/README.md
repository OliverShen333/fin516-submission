# Public archives and descriptive inputs

Inputs: Public Binance monthly ZIPs and CHECKSUM files, 2020-01 through 2026-11.

Outputs: Verified raw archives; one-second VWAP and descriptive summaries.

Runtime: Minutes to hours per market-month; storage/I/O dependent.

Commands: use the ordered commands in [PIPELINE](../../PIPELINE.md), with the source-specific Slurm template in [resources.json](../../slurm/resources.json). Full raw-stage execution has not been verified.

Copied scripts:

- `code/01_data/data_summary/compute.py`
- `code/01_data/data_summary/compute_2026.py`
- `code/01_data/data_summary/compute_dataset.py`
- `code/01_data/legacy/acquire.py`
- `code/01_data/legacy/all_month_prices.py`
- `code/01_data/legacy/audit_2026_spot_feb.py`
- `code/01_data/legacy/ext2026_prices.py`
- `code/01_data/p81_funding_stats.py`
