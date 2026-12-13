# model stage: event selection and event models


Adapter: `code/03_features_models/final23_models/pipeline.py --stage STAGE`
where STAGE is H13, H16, H17, M, or replacement. The script executes ordered
subprocesses inside its Slurm allocation and measures each with `/usr/bin/time
-v`. It never schedules child jobs. `--list` emits the ordered command list
without loading data. `--smoke` computes a full-sized 2021-01 window after the
2020-only selection, skips full reductions, and cannot supply production results.
The runtime must set DATA_DIR, RESULTS_DIR and WORK_DIR through FIN516 variables.
No-argument launcher entry points are `final23_models/stage_h13.py`,
`stage_h16.py`, `stage_h17.py`, `stage_m.py`, and `stage_replacement.py` under
the same staged models directory. Set `FIN516_SMOKE=1` for a smoke adapter.
`--list` includes explicit command vectors and conservative sequential step
dependencies; `--step N` executes one listed command when launcher splits the DAG.

## Inputs and order

All data paths below are relative to `FIN516_DATA_DIR/derived/signal_dataset_v1`.
F supplies `dev/YYYY-MM.parquet`, `lockbox_2025/YYYY-MM.parquet`, and
`lags_v4/K5/YYYY-MM.parquet` (K1 is additionally required by replacement).
H9 supplies `wf_v9_K5S_roll/tasks/YYYY-MM_h{1,5}_main_preds.parquet` and matching
`_coef.csv` files. No source may resolve a private or historical root.
A model smoke needs all thirteen F months from 2020-01 through 2021-01 plus
the 2021-01 H9 files. A global raw-only one-month smoke does not satisfy these
prerequisites; missing months must fail rather than fall back to old caches.

H13 selects from 2020-01 through 2020-12 only, then fits 60 windows with 12
training months and one test month, 2021-01 through 2025-12. H16 computes the
2020 path, 60 rolling paths, the aggregate core definitions, then core refits.
H17 selects both architectures using 2020 only, freezes them, trains five seeds
per window, and evaluates. M selects its own 23-feature architectures using
2020 only, freezes, fits OLS and all three tree grids, trains five NN seeds,
and evaluates. Selection and reduction are singleton writers. H13, H16, H17
and M must complete in graph order before replacement analyses.

The full replacement plan in `pipeline/replacement.py` keeps all 223 step
numbers. The pilot precedes the legacy month array, followed by 36 independent
metric cells. A single reduction completes the legacy checks. Selection then
freezes the design before the 60 final windows and 48 evaluation cells.
Delivery and evidence run in order at the end. The smoke plan is pilot-only.

Replacement additionally consumes freshly generated H4 K5/K1 outputs, C
collinearity results, and `wf_v6_collin_K5` prediction/diagnostic/summary files.
This last cache is a required extra predecessor for historical stage/launcher to register; the
original contract's C tables alone do not satisfy the reads. robustness stage should run the
replacement adapter before its other S1 reductions, rather than duplicate it.

## Outputs and schema

H13 writes `wf_v13_main/{checks,selection,tasks,timing,eval,fit_events}` and
results `2026-12-03_models_pruning/{features_pruned.json,acceptance.json,tables}`.
The tables include `monthly_metrics.csv`, `period_metrics.csv`,
`frozen_group_decisions.csv`, `acceptance_summary.csv`, model comparisons,
pruning, stability, leakage and hyperparameter evidence.

H16 writes `wf_v16_lasso/{sel,tasks,checks,eval}`; results
`2026-12-04_lasso_path/{core_features.json,tables}`. H17 writes
`wf_v17_mlp/{selection,tasks,weights,checks,timing,eval}`; results
`2026-12-04_mlp/{architecture_frozen.json,tables}`. M writes
`wf_v21_final23/{selection,tasks,weights,checks,timing,eval}`; results
`2026-12-05_final23_models/{architecture_frozen.json,tables}`, including
`period_metrics.csv`, `legs_metrics.csv`, `feature_loss_summary.csv`,
architecture/training logs, leakage, timing and relative model levels.

Replacement writes `wf_v28_rerun23_models_features` and results
`2026-12-05_rerun23_models_features/tables`, including `C_replacement_stats.csv`,
`report_summary.csv`, `D_pooled.csv`, and all their computed prerequisites.
Historical personal session accounting is deliberately excluded from the port.

Per-horizon H13 prediction rows have a unique `event_id` in canonical input
order, string month/day/driver, int64 start, sign, float D, float64
`Y_{cs,cp}_{norm,bps}_{actual,L0}` and
`Y_{cs,cp}_{norm,bps}__{frozen,rolling}__MODEL`. M tree files use the same
metadata and `__frozen__{O23,T23,T23old,T23legacy}` columns. MLP files contain
event_id and float64 `Y_{cs,cp}_{norm,bps}__mlp` columns (legacy H17 also keeps
the registered Huber branch). Targets use the same eligible event set at both
horizons; purge uses the raw month's last timestamp before eligibility filtering.
Metrics are keyed by horizon/period/month/driver/role/scale/model (and scheme
where applicable), with n, observed days, block days, seeds, point estimates
and paired 95% bootstrap intervals. Small-cell handling follows each original
evaluator. JSON/NPZ preserve training masks, hyperparameters and five-seed evidence.

## Resources and reproducibility

Per window: H13 2 CPUs/12 GiB, H16 2 CPUs/12 GiB, H17/M 4 CPUs/16 GiB.
The historical final23 estimate is 42.9033 allocated CPU hours for 60 windows;
this excludes selection, predecessor models and bootstrap evaluation.
The full adapter is currently a sequential orchestrator: it needs a long
allocation, not the one-hour per-window template. launcher may split its ordered
`--list` steps into selection, disjoint window tasks, and singleton reductions
as separate DAG nodes before enabling arrays. Never array the entire adapter.

H13 BLAS/OpenMP/NumExpr=1; H16 and replacement=2; H17/M BLAS/OpenMP=4,
NumExpr=1; torch intraop=4 and interop=1. Seeds, grid order, minibatch order,
feature order, and final23 h1/bps epoch extension are preserved from source.
launcher's legacy `models_v13.sbatch` must also set BLAS/OpenMP to one explicitly;
deriving them from its two-CPU allocation changes the registered execution.
The model stage adapter sets the correct profile before importing each numerical child.
Pinned sklearn is 1.7.2. Torch comes from launcher's lock or an explicitly labeled
shared calibration environment; a calibration environment is not blank proof.

## Verification commands and limits

`python replication/tests/model_stage_checks/test_static.py` checks source syntax, path/text
constraints and full/smoke command closure. In Slurm, with fresh output roots,
`python replication/tests/model_stage_checks/test_numeric.py` independently checks IC/R2/OLS,
the raw-end purge, training-only preprocessing, empty-root initialization and
the 2020 selection guard. `compare_window.py --generated NEW --reference REF
--repeat REPEAT --out comparison.json` compares canonical IDs exactly, OLS
using atol=1e-9/rtol=1e-8, trees exactly, NN IC/R2 using atol=.001/rtol=.005,
and identical NN repeats exactly. Reference paths are acceptance-only inputs.
The comparison also checks seed order and stopping epochs, and both legacy
and final architecture metadata have an exact acceptance comparison.
The M adapter runs independent tree traversal, OLS/metric and NumPy network
checks through `acceptance.py`; any failed row fails the stage. Prediction,
JSON, CSV and NPZ writers publish complete temporary files atomically.

`stage_sources.py` is a development fixture that exposes historical F/H9 read
only and records this limitation. It never copies feature or architecture
definitions, predictions or result tables as production outputs. This fixture
does not demonstrate raw or blank reproduction. Full 60-window reductions
remain unverified until a full integrated run; no smoke substitutes for them.

launcher registration: remap all `code/models_v13/*.py` to the canonical directory
`code/03_features_models/models_v13` (the public baseline mapped only three
files to sensitivity). Map every newly supplied lasso_v16/mlp_v17 Python file
to its same-named canonical directory; map rerun23_models delivery/final_evidence.
Preserve existing final23 mappings and add pipeline.py. Existing output-root
parents must exist before compatibility symlinks are traversed.
Load modules before enabling shell `set -u`: The cluster's module shell function
references an unset PS1 in noninteractive jobs. Both early-start failures are
retained in the calibration accounting, rather than relabeled as passing runs.
