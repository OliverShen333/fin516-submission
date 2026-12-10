# Delayed targets and economic evaluation

Inputs: Frozen feature inputs and predictions, dated fee scenarios.

Outputs: Delay-specific predictions, gross/net grids and selected-event cumulative series.

Runtime: Recorded requests: delay23 4 CPU/8 GiB/30 minutes per task; net grid 2 CPU/8 GiB/45 minutes. Complete stage not benchmarked.

Commands: use the ordered commands in [PIPELINE](../../PIPELINE.md), with the source-specific Slurm template in [resources.json](../../slurm/resources.json). Full raw-stage execution has not been verified.

Copied scripts:

- `code/04_trading/cumret/compute.py`
- `code/04_trading/delay23/aggregate.py`
- `code/04_trading/delay23/build.py`
- `code/04_trading/delay23/cached_hist.py`
- `code/04_trading/delay23/causal.py`
- `code/04_trading/delay23/common.py`
- `code/04_trading/delay23/fit.py`
- `code/04_trading/delay23/gate.py`
- `code/04_trading/delay23/merge.py`
- `code/04_trading/delay23/pilot_check.py`
- `code/04_trading/delay23/pipeline.py`
- `code/04_trading/delay23/reference_gross.py`
- `code/04_trading/delay23/reference_merge.py`
- `code/04_trading/delay23/signal_wf_v9_original.py`
- `code/04_trading/delay23_monthly/compute.py`
- `code/04_trading/delay23_monthly/unconditional.py`
- `code/04_trading/net_grid/compute.py`
