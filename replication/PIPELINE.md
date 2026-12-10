# Raw-data pipeline and source interfaces

These are the actual computation entrypoints copied from the repository. Run numerical stages through Slurm. This package has verified the stored-results path; the complete raw-data chain has not been run end to end. The dependency gaps at the end of this guide are material for a fresh machine.

## Configuration and scheduling

The delivery layout keeps `README.md`, `docs/`, `replication/` and the reference PDF at `paper/build/main.pdf` beside one another. The runnable manuscript is `replication/paper/`; its small inputs are in `replication/stored_results/`. Path A reads those copies and writes to a fresh `FIN516_BUILD_DIR`, with compatibility links under `FIN516_WORK_DIR`. Set `FIN516_RESULTS_DIR` to a separate result tree only when validating an independent rerun.

The source repository also has a `paper/` and `results/` pair for its original build route. Its `docs/rebuild_paper.sh` accepts `FIN516_BUILD_ROOT` (default: `TMPDIR`, then `/tmp`); `docs/verify_build.sh` accepts `VERIFY_SCRATCH_ROOT` (default: the project's cluster scratch directory). Both retain isolated build outputs. Use `FIN516_PYTHON` to select Python and `FIN516_PYTHON_MODULE` to request an optional environment module for verification. These original-route helpers require source-repository inputs that are outside the standalone delivery.

From the repository root, activate the pinned Python environment and source config.example.env. For a raw rerun, choose new directories:

```bash
source replication/config.example.env
export FIN516_WORK_DIR="${TMPDIR:-/tmp}/fin516-raw-rerun"
export FIN516_DATA_DIR="$FIN516_WORK_DIR/data"
export FIN516_RESULTS_DIR="$FIN516_WORK_DIR/new_results"
mkdir -p "$FIN516_DATA_DIR/manifests" "$FIN516_RESULTS_DIR"
```

Put these locations on a filesystem sized for several hundred GB. `config.py` creates a compatibility tree of links to the code. The trees preserve historical relative imports. Scripts use FIN516_DATA_DIR, FIN516_RESULTS_DIR and FIN516_PYTHON through this configuration. The constructor outputs retain their original relative names so later scripts find them.

Use `sbatch --parsable --dependency=afterok:JOB_ID ...` for a dependent layer after recording the previous job id. Submit month arrays with a concurrency cap allowed by the live scheduler. The commands below show each layer separately so its inputs can be checked before the next submission. Resource requests and their original script paths are in slurm/resources.json. Template log names are `repl-JOBNAME-JOBID_TASKID.out/.err` in the submission directory. Templates invoke the passed script from its historical relative directory.

## 1. Acquire and verify public archives

Generate the manifest with HEAD requests, then pass it explicitly to the immutable downloader:

```bash
"$FIN516_PYTHON" replication/fetch_manifest.py --output "$FIN516_DATA_DIR/manifests/through_2026-11.json"
cp "$FIN516_DATA_DIR/manifests/through_2026-11.json" "$FIN516_DATA_DIR/manifests/all.json"
sbatch replication/slurm/data.sbatch acquire.py --manifest "$FIN516_DATA_DIR/manifests/through_2026-11.json" --workers 2
```

Inputs: 249 monthly Binance URLs, January 2020-November 2026. Outputs: raw/binance, SHA256-verified completion receipts in manifests/results. The downloader refuses to overwrite an existing unverified archive and keeps partial files for inspection. The historical compressed-data estimate was about 96 GB for 2020-2025. Transfer alone at a sustained 10-100 MB/s would take roughly 16 minutes-2.7 hours, before checksum/retry/2026 overhead. The actual rate is unverified here.

## 2. One-second prices and RMS2 events

Price constructors accept an ISO month. Use all_month_prices.py for 2020-2025 and ext2026_prices.py for 2026:

```bash
sbatch replication/slurm/data.sbatch all_month_prices.py 2020-01
sbatch replication/slurm/data.sbatch ext2026_prices.py 2026-01
```

Repeat for all months through 2026-11. The source manifest includes protocol hashes; config exposes the bundled all_months_v1.json under the historical legacy/research path. Outputs are derived/all_months_v1/prices/YYYY-MM/{spot,perp}.parquet. Use the adapted 2026 constructor because exact duplicate records can span nonadjacent chunks. Do not forward-fill the underlying one-second VWAP itself.

For 2020-2025, event and formation commands are:

```bash
sbatch --array=0-71%4 replication/slurm/rms_features.sbatch stage2_rms_full.py features
sbatch --array=0-71%4 replication/slurm/rms_catalogue.sbatch stage2_rms_full.py catalogue
sbatch --array=0-71%4 replication/slurm/rms_outcomes.sbatch stage2_rms_full.py outcomes
sbatch --array=0-71%4 replication/slurm/formation.sbatch stage3_formation.py monthly
sbatch replication/slurm/formation_aggregate.sbatch stage3_formation.py aggregate
sbatch --array=0-71%4 replication/slurm/continuous_monthly.sbatch stage3_continuous.py monthly
sbatch replication/slurm/continuous_prepare.sbatch stage3_continuous.py prepare
sbatch replication/slurm/funding_prepare.sbatch stage3_funding.py prepare
sbatch replication/slurm/events.sbatch signal_dataset_build.py
sbatch --array=0-71%4 replication/slurm/missing_v4.sbatch build_lags_v4.py
```

Each layer waits for the preceding required layer. Outputs: derived/stage2_rms_full_v1, stage3_formation_v1, stage3_continuous_v1, stage3_funding_v1 and signal_dataset_v1/{dev,lockbox_2025,lags_v4/K5,lags_v4/K1}. These constructors retain their numerical assertions and original month indexing. Stage2 feature/formation templates request one CPU, 4 GiB and 20 minutes per task. The entire stage runtime is unmeasured.

For 2026, copied ext2026_catalogue.py, ext2026_funding.py, ext2026_signal_build.py and the adapted build_lags_2026.py extend the month list and preserve eligibility rules. Their original setup depends on already completed historical stage outputs; this layer has not been exercised from an empty data root.

## 3. Model selection, monthly fits and evaluation

Final23 architecture selection and rolling monthly tasks use these interfaces:

```bash
sbatch replication/slurm/final23_models.sbatch select_arch.py norm
sbatch replication/slurm/final23_models.sbatch select_arch.py bps
sbatch replication/slurm/final23_models.sbatch freeze.py
sbatch --array=0-59%4 replication/slurm/final23_models.sbatch month.py
sbatch --array=0-11%4 replication/slurm/final23_models.sbatch eval_bundle.py
sbatch replication/slurm/final23_models.sbatch merge.py
```

Selection uses the 2020 training year. Every validation month trains on its previous 12 months, purges 3,600 seconds and performs preprocessing and hyperparameter selection within training. Predictions cover h=1 and h=5 for bp and normalized targets. Outputs: derived/signal_dataset_v1/wf_v21_final23 and the corresponding result tables. Recorded allocation: four CPUs, 16 GiB, one-hour limit. Actual final23 window walls were 452-1,008 seconds, median 635 seconds, across 60 windows; cumulative 42.9033 CPU hours. This is evidence for that model stage only.

The numerical evaluator also reads old wf_v13_main and legacy M0/M6/MLP predictions for event-id parity and comparison rows. Reconstructing those predecessor predictions is a known from-zero gap. Existing stored tables support Path A independently of these caches.

General-feature and general-model interfaces:

```bash
sbatch --array=0-71%4 replication/slurm/events.sbatch signal_general_build.py
sbatch --array=0-59%4 replication/slurm/general23.sbatch fit23.py
sbatch replication/slurm/gmlp23.sbatch run.py select norm
sbatch replication/slurm/gmlp23.sbatch run.py select bps
sbatch --array=0-59%4 replication/slurm/gmlp23.sbatch run.py fit
```

General23 requests four CPUs, 32 GiB and three hours; general MLP requests four CPUs, 24 GiB and two hours. Additional model/evaluation options are defined in the copied script __main__ blocks. Initialization of frozen architecture JSONs, output folders and old comparison caches must match the recorded specification. The original CPU PyTorch version was not recovered.

## 4. Delay-specific targets, fits and economic evaluation

```bash
sbatch --array=0-71%4 replication/slurm/delay23.sbatch build.py
sbatch --array=0-59%4 replication/slurm/delay23.sbatch fit.py
sbatch --array=0-11%4 replication/slurm/delay23.sbatch aggregate.py
sbatch replication/slurm/delay23.sbatch merge.py
sbatch replication/slurm/net_grid.sbatch compute.py
sbatch replication/slurm/delay23_monthly.sbatch compute.py
sbatch replication/slurm/cumret.sbatch compute.py
```

Outputs: wf_v24_delay23/cache and monthly predictions; delay23 summary/cost tables; net-return grids; monthly calibration; cumulative selected-event parquet. Delay23 uses four CPUs, 8 GiB, 30 minutes; net-grid uses two CPUs, 8 GiB, 45 minutes. Targets use exact-second entry and backward-looking exit prices; future missing prices do not determine the past eligibility sample. All fixed thresholds are retained; fewer than 1,000 events are flagged for disclosure. These are event-level gross/net diagnostics, without an overlapping-position portfolio simulation.

## 5. Held-out evaluation, physical legs and sensitivity

The actual formal 2026 fit sources are prepare_adapted.py and fit_adapted.py under code/05_sensitivity/oos_adapted. They support `--sample oos2026 --months 2026-01,...,2026-11 --output NEW_DATA_OUTPUT --result NEW_RESULT_OUTPUT`, with `--kind signal` or `--kind delay` and a month `--index`. The source authorization requires the original frozen protocol commit and unseal token. Those historical authorization conditions are preserved in the copies; they are a documented portability gap for a git-archive recipient.

Once the monthly prediction caches exist, the physical-leg and lead-D layers run as follows:

```bash
sbatch --array=0-78%4 replication/slurm/leg_data.sbatch run.py
sbatch replication/slurm/leg_data.sbatch finalize.py
sbatch replication/slurm/scale_diag.sbatch run.py cuts
sbatch --array=0-47%4 replication/slurm/scale_diag.sbatch run.py core
sbatch --array=0-10%4 replication/slurm/scale_diag.sbatch table.py fit2026
sbatch --array=0-11%4 replication/slurm/scale_diag.sbatch table.py table
sbatch replication/slurm/scale_diag.sbatch finalize.py
sbatch --array=0-70%4 replication/slurm/lead_d_base.sbatch compute.py fit
sbatch replication/slurm/lead_d_base.sbatch compute.py aggregate
```

The exact array indices must match each source's task list; see its `main_task`, `MONTHS`, event-type/base loops and checks before submission. Leg-data requests one CPU/4 GiB/45 minutes. Scale diagnostics request one CPU/8 GiB/one hour, with a measured core pilot near 84 seconds. Lead-D requests are preserved in its template. Output names are the copied stored_results directory names.

The stage README also lists block-length, inverse-D interaction, forward-filled entry, event-definition, zero-share, ratio, tick and referee computations. Their original entrypoints and allocations are copied, while their complete prerequisite graphs and runtimes have not been exercised in a new data root. Some estimators dynamically extract definitions from older modules; source_map.json distinguishes the copied dependencies from historical code excluded from the package. Any missing older module is an unresolved dependency rather than permission to substitute another model.

## 6. Paper assets and verification

Use Path A in README.md after the rerun result tables are reconciled to the stored results. Set FIN516_RESULTS_DIR to the independent rerun's results if testing new outputs. Rebuild into a new directory. All generated table bytes, macro definitions, page text and figure/page pixels must reconcile before calling the rerun equivalent.

## Known unverified dependencies

1. A complete from-zero run has not been executed. Historical directory initialization, predecessor predictions, dynamic old-module references and the frozen 2026 authorization have not all been reconstructed into a single launcher.
2. The original PyTorch interpreter is absent and its package version has not been recovered. requirements.txt pins the verified stored-results environment only.
3. Copied sources retain file-existence guards and some historical assertions against already completed prediction caches. Fresh runs need those predecessor layers before final23 and 2026 model fits.
4. Stage wall limits come from real job scripts. Apart from the recorded final23 and scale-pilot figures, they are ceilings, not measured runtimes. The days-to-weeks full-pipeline budget is an estimate.
5. Source-to-asset mappings are verified for the current paper objects. Raw estimator provenance and historical once-only access order require the original operational evidence; rebuilding a PDF does not independently validate that history.
