# general-model stage general features and models


The numerical sources keep H18 and general23 separate. H18 uses 33 general
features, the H13-selected event feature list, three tree configurations and a
300-iteration ceiling. General23 uses 23 features, six configurations and its
registered staged stopping rule (ceiling 600). General MLP architecture selection
uses only 2020, then each rolling window fits five seeds with the original
minibatch order, inner 10/2 month split, clipping and 3,600-second purges.

All paths below are relative to explicit `FIN516_DATA_DIR`, `FIN516_RESULTS_DIR`
and `FIN516_WORK_DIR`. No adapter submits jobs or reads bundled results.

## Entry points and scheduling

`python replication/code/03_features_models/general_v18/adapter.py G --month 2021-01`
builds one general table. `H18 --month 2021-01` fits the original predecessor.
`tree --month 2021-01` fits and evaluates general23. `select --scale bps`
and `select --scale norm` precede `mlp --month 2021-01`.

Append `--tasks` to `G`, `H18` or `GM` to emit an explicit JSON task graph.
`--months 2021-01` selects one production-size evaluation window, with all 12
training months still required. G supports 2020-01 through 2025-12; model windows
support 2021-01 through 2025-12. A `FIN516_TASK_JSON` object may supply `months`.
Task records contain `id`, argv-array `argv`, `dependencies`, root-prefixed
`outputs`, `cpus`, `memory`, and `time_seconds`. Paths in argv are relative to
the repository root. Dependencies inside a graph name other records; launcher supplies
`FIN516_PYTHON` with the locked interpreter path when emitting task commands and
the external G/H13/M dependencies. GM deliberately requires graph scheduling
instead of attempting a multi-day singleton or nested submissions.

GM tasks include architecture selection, tree and MLP window fits, per-combination
period/continuity/paired/driver evaluation and final reductions. MLP paired tasks
depend on the completed tree reduction. T2 has only horizon 5; its horizon-1
combinations never become tasks. All production grids, epochs and seeds remain
enabled in a one-window smoke. There is no reduced-training production mode.
Task records also declare `input_months` for training/selection and G's adjacent
`padding_months`, so the launcher can include the complete raw-derived prerequisites.

Each child command writes `/usr/bin/time -v` evidence beneath `work:logs/general_models`.
launcher provides atomic stage receipts and source/environment/input hashes. Prediction
Parquets are written via a temporary file and atomic rename. A failed task may
leave incomplete CSV diagnostics, but cannot receive a successful stage receipt.
Do not reuse a failed run without removing only that task's incomplete outputs.

## Inputs and schemas

G reads `derived/stage2_rms_full_v1/features/{month}.parquet` (clock, spot, perp,
basis, mu, sigma2, eligible2, reset), monthly paired prices (quantity and buy
quantity), the prior month's last 3,600 seconds and next month's first 60 seconds,
`stage3_formation_v1/formation_rms2.parquet`,
`stage3_funding_v1/funding.parquet`, monthly signal event IDs and K5 lags.
All these inputs must be newly produced by data stage for raw acceptance.

G writes `data:derived/general_dataset_v2_K5S/{month}.parquet` and `qc/{month}.json`.
Its unique key is integer `clock`. Metadata columns are `month`, `day` (UTC,
event convention clock minus one), boolean `grid5`, boolean `event`, nullable
`event_id`, `sign` (int8), and float state/formation/funding columns. Both horizons
1 and 5 include float64 `s{1..5}_h{h}`, `p{1..5}_h{h}`, `ys_h{h}`, `yp_h{h}`,
boolean `hist_ok_h{h}`, `fut_ok_h{h}`, `tzero_{s,p}_h{h}`, and int16
`age_max_{s,p}_h{h}`, `tage_{s,p}_h{h}`. Evaluation-only future-age columns never
enter the feature design. All selected targets must be finite. The original
v1 general table was used only for acceptance counts; G now checks its candidate
grid mask and complete trigger set directly, eliminating that frozen prerequisite.

H18 reads G's 13 months, H13's
`results:2026-12-03_models_pruning/features_pruned.json`, and the same 13 event and
K5-lag months. It writes `derived/signal_dataset_v1/wf_v18_unified/preds/{month}.parquet`
plus `trials`, `coef`, `diag`, `importance`, `leakage`, `symmetry`, `timing`.
The helper `fit14.py` is the unchanged numerical helper from general_v14/fit.py;
standalone historical v14 forecasts are not read by H18 or GM.

Prediction keys preserve G's canonical clock order and the metadata columns.
Targets are `h{h}_{leg}_{scale}_y`; predictions and training-mean baselines are
`h{h}_{leg}_{scale}_{model}` and the same name suffixed `0`.
Legs are cs/cp (repair) and rs/rp (raw), scales bps/norm. H18 and tree predictions
are float32; MLP predictions preserve float64 seed averages, targets float32.
L0/L1/L2/T1/T3 predict repair legs; L3a/L3/T2 predict raw legs. M1 has horizons
1 and 5; M2 and T2 have horizon 5 only.

GM writes `wf_v23_general23` and `wf_v25_gmlp23` under
`data:derived/signal_dataset_v1`, architecture metadata in
`results:2026-12-05_gmlp23`, and all result tables under
`results:2026-12-05_{general23,gmlp23}/tables`. Reductions produce the manuscript
inputs `headline_wide.csv`, `jump.csv`, `event_vs_grid.csv`, `mlp_vs_t1.csv`,
plus period/monthly metrics and details, driver comparisons, symmetry, leakage,
feature-group permutation importance, coefficient and training diagnostics.
Metric keys are period/horizon/leg/scale/model/subset/axis/bin/metric; point value,
ci_lo, ci_hi and integer n use the original daily sufficient-statistic bootstrap.
Monthly blocks are 3 days, period blocks 7 days, 9,999 draws and original seeds.
General23 and MLP reductions also emit `acceptance.json` and fail on numerical,
sample or production-fit completeness failures. General23 reconciles H18 row
counts and checks its independent least-squares evidence; MLP independently
forwards the saved weights and verifies its architecture/seed/epoch structure.

## Resources and acceptance

Use `module purge; module load anaconda3/2025.12` inside each Slurm job. G requests
1 CPU/8 GiB/30 minutes (the 13-month calibration peaked below 5 GiB). H18 initially requests its recorded 8 threads/32 GiB/3
hours; tree and MLP request 4 CPUs/32 GiB/3 hours. Reductions use 1 CPU/16 GiB;
one-window postprocessing uses 1 CPU/8 GiB. Multi-month postprocessing initially
requests 1 CPU/32 GiB/3 hours because paired routines retain both full prediction
panels and concatenations in memory; this full-period allowance is a source-based
estimate, not a measured full run. Set OPENBLAS_NUM_THREADS, OMP_NUM_THREADS and
MKL_NUM_THREADS to the registered task allocation; MLP uses four torch threads
and one interop thread. launcher must pin joblib and threadpoolctl alongside sklearn;
general23's cached histogram implementation imports sklearn internals.

Observed January 2021 calibration costs (historical upstream inputs; newly rebuilt
general tables) are below. These are not complete raw-run measurements.

| Stage | Slurm wall | CPUs | Slurm peak RSS |
|---|---:|---:|---:|
| H18 fit | 20m12s | 8 | 11.33 GiB |
| General23 fit and monthly evaluation | 56m02s | 4 | 9.82 GiB |
| General MLP fit and monthly evaluation | 20m11s | 4 | 8.50 GiB |
| MLP architecture selection, both scales | 13m38s | 4 | 8.80 GiB |

The completed one-window calibration has exact historical-reference predictions
for H18, general23 and MLP, exact monthly point estimates and confidence endpoints,
and exact separately fitted H18/MLP repeats. All seven contract tests and both
aggregate acceptance files passed. The 60 tree diagnostic tasks used 1,159 total
CPU-seconds (maximum 20 seconds/task, peak 0.40 GiB); the 12 MLP tasks used 180
CPU-seconds (maximum 18 seconds/task, peak 0.46 GiB). One-window jump/event-grid
tables are freshly computed; their reference tables pool all 60 historical
windows and cannot serve as same-sample numeric comparisons for this smoke.

Run `python replication/tests/general_stage_checks/test_contract.py` in Slurm with H13 metadata in
the configured results root. It checks feature/grid identity, the registered OR
sampling rule, exact symmetric linear predictions with missingness and graph
dependencies/writer uniqueness, cached-tree parity and complete reduction file
selection. `compare_predictions.py --new FILE --reference
FILE --output JSON` compares explicit files with exact rows/targets/tree arrays
and OLS atol 1e-9, rtol 1e-8. `--neural` compares IC and R2 separately for each
sample/bin/model/scale at atol .001, rtol .005; architecture/epochs/seeds and
rounding changes still require separate review. Repeated locked reruns should
be exact. CI endpoints retain the global contract's tolerance.

Development calibrations using historical derived inputs do not establish raw
acceptance. The blank run still requires data stage's complete 13-month prerequisites,
model stage's newly selected metadata and launcher's locked torch environment. Every measured


## Requests to the launcher

Correct CONTRACTS.md's G output to `data:derived/general_dataset_v2_K5S`, matching
all actual readers; it is not nested beneath signal_dataset_v1. Register the
explicit task subgraphs rather than one GM singleton. H18 may remain monthly
tasks; its public adapter path is given above. H18 table reduction is unnecessary
for GM's inputs, which use its newly produced predictions and paired comparisons.
If legacy compatibility paths are needed downstream, map `code/general_v18/*`
to `code/03_features_models/general_v18/*`, including fit14.py; the direct general-model
adapter requires no source_map change. Ensure result parents for architecture
JSONs exist before MLP selection; its writer also creates them.

## Shared calibration environment recipe

`build_calibration_env.py --env-dir ENV` creates a Python 3.13.9 venv using the
documented module's site packages and tries the exact recorded CPU torch release
before considering a replacement. It records wheel SHA256 hashes, pip freeze,
import order, CPU/BLAS information, deterministic/thread settings and Slurm job.
This is explicitly a calibration environment, not the final lock.

Where compute nodes lack outbound networking, stage wheels on the approved
network-enabled host with `python -m pip download --only-binary=:all:
--index-url https://download.pytorch.org/whl/cpu --dest ENV/wheelhouse
torch==2.15.0+cpu`, then invoke the recipe with `--offline` in Slurm. Only the
official PyTorch CPU index and PyPI supply wheel inputs. Offline mode requires
the exact recorded wheel, installs with `--no-index --find-links`, and runs its
import check in Slurm. `ENV_RECEIPT.md` lists all wheel names and hashes.
