# Events and causal features

Inputs: One-second spot/perpetual prices and funding rates.

Outputs: RMS2 catalogues, formation and funding tables, K5/K1 lag tables.

Runtime: One task per month; complete stage not benchmarked.

Commands: use the ordered commands in [PIPELINE](../../PIPELINE.md), with the source-specific Slurm template in [resources.json](../../slurm/resources.json). Full raw-stage execution has not been verified.

Copied scripts:

- `code/02_events/convergence_v12/bridge.py`
- `code/02_events/convergence_v12/browser_diag.py`
- `code/02_events/convergence_v12/common.py`
- `code/02_events/convergence_v12/compute.py`
- `code/02_events/convergence_v12/ic_base.py`
- `code/02_events/convergence_v12/monthly_base.py`
- `code/02_events/convergence_v12/sample_ids.py`
- `code/02_events/convergence_v12/verify.py`
- `code/02_events/events_v12/analyze.py`
- `code/02_events/events_v12/daily_share.py`
- `code/02_events/events_v12/monthly_extra.py`
- `code/02_events/legacy/ema_missing_revision.py`
- `code/02_events/legacy/ext2026_catalogue.py`
- `code/02_events/legacy/ext2026_common.py`
- `code/02_events/legacy/ext2026_funding.py`
- `code/02_events/legacy/ext2026_signal_build.py`
- `code/02_events/legacy/signal_dataset_build.py`
- `code/02_events/legacy/signal_general_build.py`
- `code/02_events/legacy/signal_io.py`
- `code/02_events/legacy/signal_lags_build.py`
- `code/02_events/legacy/stage2_rms_full.py`
- `code/02_events/legacy/stage2_rms_results.py`
- `code/02_events/legacy/stage3_conditional.py`
- `code/02_events/legacy/stage3_continuous.py`
- `code/02_events/legacy/stage3_event_features.py`
- `code/02_events/legacy/stage3_event_regression.py`
- `code/02_events/legacy/stage3_formation.py`
- `code/02_events/legacy/stage3_funding.py`
- `code/02_events/legacy/stage3_period.py`
- `code/02_events/missing_v4/aggregate_v4.py`
- `code/02_events/missing_v4/build_lags_v4.py`
- `code/02_events/missing_v4/check_parity.py`
- `code/02_events/missing_v4/make_tables.py`
- `code/02_events/missing_v4/pilot_qc.py`
- `code/02_events/missing_v4/signal_wf_v4.py`
