# Full raw-data run report

This report records one complete execution of the pipeline from the raw Binance archives on a Slurm cluster, and the comparison of its output with the results delivered in `replication/stored_results`. Every figure below was measured from the run's receipts, comparison files and isolation traces. Section 8 gives the commands that reproduce the figures.

## 1. Run provenance

| Item | Value |
|---|---|
| Execution | Slurm cluster, 8 simultaneous tasks per array, arrays of up to 32 tasks |
| Isolation | Production jobs ran in a sandbox that hides the delivered results (section 5) |

Every task receipt of the run records the SHA256 digest of the numerical source of its stage and the hash of each file in that scope (`numerical_source` in `work/receipts/*.json`). The scope of a stage is the list of files in `replication/pipeline/numerical_scopes.json`, and `replication/pipeline/source_scope.py` computes the digest. The table below compares, for each of the 39 stages, the digest recorded by the run with the digest of the same stage computed on the published tree.

The published tree and the run have an identical numerical source digest in 4 of the 39 stages: `init`, `environment`, `claims` and `PDF`. The digest differs in the other 35 stages. The differences fall in these kinds of change:

- **W, message and comment wording.** Work-package labels in docstrings, error messages and log directory names are replaced by descriptive names (12 files).
- **T, check tolerances.** In-run consistency checks that compared two computed arrays for exact equality, or at an absolute 1e-9, use the shared band of `replication/analytic.py` (an absolute 1e-9 plus a relative 1e-8 per cell, with counts, identifiers and integers compared exactly). In the comparison stage, the tolerance rules of the run (a main tolerance file and a second one that extended it) are one rule set, `comparison_tolerances.json`, in the published tree, and the comparison scripts apply it in a single pass. These changes decide whether a check passes. They do not change a value that a stage computes.
- **M, module names and scope.** The entry modules `event_def_sens/pipeline.py` and `ffill_entry/pipeline.py` are renamed `event_def_pipeline.py` and `ffill_pipeline.py`, and their importers are updated. Four files below `code/05_sensitivity/sensitivity/` are declared in the scope of `S2` in the published tree and are absent from the file lists recorded by the run.
- **R, raw-input registration.** `raw_inputs.py` verifies every archive of `raw_data_manifest.json` by size and SHA256, and `raw_receipts_2026.json` labels the 2026 files `verified` instead of `local_sha256_only`.
- **F, task layout.** `pipeline/formation.py` is part of the scope of `F` in the published tree and is absent from the file list recorded by the run (section 3).
- **X, individual changes.** `catalogue_summary.py` (`DS`) writes the funnel check to its own file `catalogue_funnel_check.json` and asserts equality with the published `catalogue_summary.json`. `rerun23_lead/aggregate.py` renames the event-group labels of one exported table. `supp23/aggregate.py` reads the legacy pooled R-squared table from the signal data directory. `supp23/composition_kernels.py` changes the wording of the composition label and the verdict string it tests. `pred_fall/recover_E.py` accumulates the squared residuals per day in double precision. `rebuild.py` adds `shipped_pdf_sha256` to `comparison.json`. `oos2026/frozen_spec.json` words its amendment note differently.
- **D, paper text.** The title footnote, one appendix input and two result paragraphs of the paper sources differ (`L`, `A`).

In none of these files does an estimator, split, selection rule, seed or output value of a stage change. Some recorded digests differ in files that the tasks with that digest did not run: the 27 `S1` receipts with the older digest include five `supp23/aggregate.py part` tasks, which do not call the changed `finish` function, and the `S1` task that runs `finish` records the published file; the 40 `S2` receipts with an older `recover_E.py` belong to other tasks, and the receipt of the one task that runs `recover_E.py` records the published file. The paths are relative to `replication/`.

| Stage | Receipts | Source digest | Files that differ (kind) |
|---|---:|---|---|
| `init` | 1 | identical | none |
| `environment` | 1 | identical | none |
| `R` | 1 | differs | `code/01_data/inputs/raw_receipts_2026.json` (R); `code/01_data/raw_inputs.py` (R); `code/01_data/run_stage.py` (W) |
| `D` | 83 | differs | `code/01_data/inputs/raw_receipts_2026.json` (R); `code/01_data/raw_inputs.py` (R); `code/01_data/run_stage.py` (W) |
| `DA` | 166 | differs | `code/01_data/inputs/raw_receipts_2026.json` (R); `code/01_data/raw_inputs.py` (R); `code/01_data/run_stage.py` (W) |
| `funding` | 1 | differs | `code/01_data/inputs/raw_receipts_2026.json` (R); `code/01_data/raw_inputs.py` (R); `code/01_data/run_stage.py` (W) |
| `E_features` | 83 | differs | `code/01_data/inputs/raw_receipts_2026.json` (R); `code/01_data/raw_inputs.py` (R); `code/01_data/run_stage.py` (W) |
| `E_catalogue` | 1 | differs | `code/01_data/inputs/raw_receipts_2026.json` (R); `code/01_data/raw_inputs.py` (R); `code/01_data/run_stage.py` (W) |
| `E_outcomes` | 83 | differs | `code/01_data/inputs/raw_receipts_2026.json` (R); `code/01_data/raw_inputs.py` (R); `code/01_data/run_stage.py` (W) |
| `F` | 1 | differs | `analytic.py` (T); `code/01_data/inputs/raw_receipts_2026.json` (R); `code/01_data/raw_inputs.py` (R); `code/01_data/run_stage.py` (W); `code/02_events/missing_v4/check_parity.py` (T); `code/02_events/missing_v4/signal_wf_v4.py` (T); `pipeline/formation.py` (F) |
| `H4` | 61 | differs | `analytic.py` (T); `code/02_events/missing_v4/check_parity.py` (T); `code/02_events/missing_v4/signal_wf_v4.py` (T); `code/driver_v8/pipeline.py` (W); `pipeline/historical.py` (W) |
| `H8` | 1 | differs | `analytic.py` (T); `code/02_events/missing_v4/check_parity.py` (T); `code/02_events/missing_v4/signal_wf_v4.py` (T); `code/driver_v8/pipeline.py` (W); `code/driver_v8/refit.py` (T); `pipeline/historical.py` (W) |
| `H9` | 1 | differs | `analytic.py` (T); `code/driver_v8/pipeline.py` (W); `code/driver_v8/refit.py` (T); `code/regime_v9/analyze_metrics.py` (T); `code/regime_v9/signal_wf_v9.py` (T); `pipeline/historical.py` (W) |
| `C` | 172 | differs | `analytic.py` (T); `code/03_features_models/collinearity_v6/aggregate_v6.py` (T); `code/03_features_models/collinearity_v6/signal_wf_v4_original.py` (T); `code/03_features_models/collinearity_v6/signal_wf_v6.py` (T); `code/driver_v8/pipeline.py` (W); `code/driver_v8/refit.py` (T); `code/regime_v9/analyze_metrics.py` (T); `code/regime_v9/signal_wf_v9.py` (T); `pipeline/historical.py` (W) |
| `H13` | 98 | differs | `analytic.py` (T); `code/03_features_models/final23_models/pipeline.py` (W); `code/03_features_models/models_v13/signal_wf_v9_original.py` (T) |
| `H16` | 135 | differs | `analytic.py` (T); `code/03_features_models/final23_models/pipeline.py` (W); `code/03_features_models/lasso_v16/signal_wf_v9_original.py` (T) |
| `H17` | 124 | differs | `analytic.py` (T); `code/03_features_models/final23_models/pipeline.py` (W); `code/03_features_models/mlp_v17/signal_wf_v9_original.py` (T) |
| `G` | 72 | differs | `analytic.py` (T); `code/03_features_models/general_v18/adapter.py` (W); `code/03_features_models/general_v18/event_template.py` (T) |
| `H18` | 60 | differs | `analytic.py` (T); `code/03_features_models/general_v18/adapter.py` (W); `code/03_features_models/general_v18/event_template.py` (T) |
| `M` | 125 | differs | `analytic.py` (T); `code/03_features_models/final23_models/pipeline.py` (W); `code/03_features_models/final23_models/signal_wf_v9_original.py` (T); `code/03_features_models/final23_models/stage_h13.py` (W); `code/03_features_models/final23_models/stage_h16.py` (W); `code/03_features_models/final23_models/stage_h17.py` (W); `code/03_features_models/final23_models/stage_m.py` (W); `code/03_features_models/final23_models/stage_replacement.py` (W) |
| `GM` | 196 | differs | `analytic.py` (T); `code/03_features_models/general23/compare23.py` (T); `code/03_features_models/general23/event_template.py` (T); `code/03_features_models/general_v18/adapter.py` (W); `code/03_features_models/general_v18/event_template.py` (T); `code/03_features_models/gmlp23/accept.py` (T); `code/03_features_models/gmlp23/event_template.py` (T); `code/03_features_models/gmlp23/post.py` (T) |
| `FE` | 1 | differs | `code/01_data/inputs/raw_receipts_2026.json` (R); `code/01_data/raw_inputs.py` (R); `code/01_data/run_stage.py` (W) |
| `T` | 225 | differs | `analytic.py` (T); `code/04_trading/delay23/causal.py` (T); `code/04_trading/delay23/signal_wf_v9_original.py` (T); `code/04_trading/run_stage.py` (W) |
| `O` | 14 | differs (2 recorded digests) | `analytic.py` (T); `code/03_features_models/oos2026/acceptance.py` (T); `code/03_features_models/oos2026/descriptive.py` (T); `code/03_features_models/oos2026/descriptive_acceptance.py` (T); `code/03_features_models/oos2026/frozen_spec.json` (X); `code/04_trading/run_stage.py` (W); `code/05_sensitivity/oos_adapted/lag_validate.py` (T) |
| `Q1` | 22 | differs | `analytic.py` (T); `code/05_sensitivity/referee_pkg1/economics_c.py` (T); `code/05_sensitivity/referee_pkg1/fit.py` (T) |
| `replacement` | 208 | differs (2 recorded digests) | `analytic.py` (T); `code/03_features_models/final23_models/pipeline.py` (W); `code/03_features_models/rerun23_models/causal_pilot.py` (T); `code/03_features_models/rerun23_models/common.py` (T); `code/03_features_models/rerun23_models/d_tolerance.py` (T) |
| `S1` | 145 | differs (2 recorded digests) | `code/05_sensitivity/rerun23_lead/aggregate.py` (X); `code/05_sensitivity/rerun23_lead/driver_tables.py` (T); `code/05_sensitivity/rerun23_lead/legacy_gate.py` (T); `code/05_sensitivity/supp23/aggregate.py` (X); `code/05_sensitivity/supp23/composition_kernels.py` (X); `code/driver_v8/pipeline.py` (W); `code/regime_v9/analyze_metrics.py` (T) |
| `MD` | 287 | differs | `code/03_features_models/final23_diag/predict.py` (T) |
| `O_post` | 1 | differs | `code/03_features_models/oos2026/frozen_spec.json` (X); `code/04_trading/run_stage.py` (W) |
| `O_descriptive` | 1 | differs | `code/03_features_models/oos2026/frozen_spec.json` (X); `code/04_trading/run_stage.py` (W) |
| `Q2` | 166 | differs | `code/01_data/run_stage.py` (W); `code/03_features_models/final23_diag/predict.py` (T); `code/03_features_models/final23_models/pipeline.py` (W); `code/03_features_models/general_v18/adapter.py` (W); `code/04_trading/run_stage.py` (W); `code/05_sensitivity/ols_groups/run.py` (T); `code/05_sensitivity/referee_pkg1/economics_c.py` (T); `code/05_sensitivity/referee_pkg1/fit.py` (T); `code/05_sensitivity/referee_pkg2/e_finish.py` (T); `code/05_sensitivity/referee_pkg2/legacy.py` (T); `code/05_sensitivity/referee_pkg2/prediction_parity.py` (W); `code/05_sensitivity/referee_pkg2/repair_e_cache.py` (T) |
| `DS` | 1 | differs | `code/01_data/catalogue_summary.py` (X); `code/01_data/inputs/raw_receipts_2026.json` (R); `code/01_data/raw_inputs.py` (R); `code/01_data/run_stage.py` (W) |
| `S2` | 650 | differs (6 recorded digests) | `code/05_sensitivity/event_def_sens/boundary.py` (M); `code/05_sensitivity/event_def_sens/cost.py` (M); `code/05_sensitivity/event_def_sens/event_def_pipeline.py` (M); `code/05_sensitivity/event_def_sens/finish.py` (M); `code/05_sensitivity/event_def_sens/models.py` (M); `code/05_sensitivity/event_def_sens/pipeline.py` (M); `code/05_sensitivity/event_def_sens/summarize.py` (M); `code/05_sensitivity/ffill_entry/evaluate.py` (M); `code/05_sensitivity/ffill_entry/ffill_pipeline.py` (M); `code/05_sensitivity/ffill_entry/finish.py` (M); `code/05_sensitivity/ffill_entry/pipeline.py` (M); `code/05_sensitivity/od_interact/run.py` (T); `code/05_sensitivity/pred_fall/diagnose_E.py` (T); `code/05_sensitivity/pred_fall/finalize.py` (T); `code/05_sensitivity/pred_fall/recover_E.py` (X); `code/05_sensitivity/role_lags/finalize.py` (T); `code/05_sensitivity/role_lags/run.py` (T); `code/05_sensitivity/scale_diag/table.py` (T); `code/05_sensitivity/sensitivity/closeout.py` (M); `code/05_sensitivity/sensitivity/finish.py` (M); `code/05_sensitivity/sensitivity/finish_chain.py` (M); `code/05_sensitivity/sensitivity/p1_window.py` (M); `code/05_sensitivity/slopes_direct/finalize.py` (T); `code/05_sensitivity/slopes_direct/run.py` (T); `code/05_sensitivity/zero_share/count.py` (T); `code/driver_v8/pipeline.py` (W); `code/regime_v9/analyze_metrics.py` (T) |
| `cumret` | 1 | differs | `code/04_trading/run_stage.py` (W) |
| `claims` | 1 | identical | none |
| `L` | 1 | differs | `paper/main.tex` (D); `paper/sections/02_data.tex` (D); `paper/sections/04_results.tex` (D) |
| `A` | 1 | differs | `paper/main.tex` (D); `paper/sections/02_data.tex` (D); `paper/sections/04_results.tex` (D); `rebuild.py` (X) |
| `PDF` | 1 | identical | none |
| `comparison` | 0 (1 failure record) | differs | `code/06_paper_assets/comparison_known_classes.json` (T); `code/06_paper_assets/comparison_tolerances.json` (T); second tolerance file of the run, absent from the published tree (T); `code/06_paper_assets/paper_precision.py` (T); `compare_paper_build.py` (T); `compare_results.py` (T) |

Stages with more than one recorded digest: `S2` has six (265, 104, 9, 232, 37 and 3 receipts), `S1` two (27 and 118), `replacement` two (97 and 111) and `O` two (3 and 11). The table lists the union of the differing files. The tree itself was checked with the stored-results rebuild (section 7), not with a second raw-data run.

## 2. Raw archives

All 278 archives of `raw_data_manifest.csv` were verified by size and SHA256 against the manifest: 278 of 278, 102,482,079,490 bytes (95.44 GiB).

## 3. Tasks

| Item | Count |
|---|---:|
| Stages | 39 |
| Tasks in the default plan of the published tree | 3,532 |
| Tasks executed in the run | 3,193 |
| Tasks with a receipt (38 stages) | 3,192 |
| Receipts with status `succeeded` | 3,192 |
| Failed receipts in the final state | 0 |

The default plan (`bash replication/run_all.sh --dry-run`) has 3,532 tasks in 276 Slurm submissions. The run executed 3,193 tasks, 339 fewer. The two plans have the same task count in 36 of the 39 stages. They differ in three stages, which the run executed as one task each and which the published tree splits into per-month, per-window or per-fold tasks:

| Stage | Tasks in the run | Tasks in the published plan | Difference |
|---|---:|---:|---:|
| `F` | 1 | 219 | 218 |
| `H8` | 1 | 60 | 59 |
| `H9` | 1 | 63 | 62 |
| Total | 3 | 342 | 339 |

The counts of the run are those of `work/job_index.json`; the counts of the plan are the sum of the `tasks` fields of the launcher's dry-run output. The reference figures below (3,192 receipts, 1,063 allocated CPU hours) therefore describe the executed layout, not the 3,532 tasks of the published plan.

The 3,193rd executed task is the `comparison` stage. It ran once to completion in 242 seconds and wrote its outputs. Its exit status is 1, because the comparison command exits with 1 whenever a compared cell differs from its delivered value by more than the tolerance of its class (section 6 lists every differing cell). The stage therefore has a failure record and no receipt.

## 4. Resources

| Item | Measured |
|---|---:|
| Allocated CPU hours (receipt elapsed time times requested CPUs, 3,192 tasks) | 1,063.1 |
| Task hours (receipt elapsed time) | 317.6 |
| Largest consumers (CPU hours) | GM 437.0, H18 207.1, H13 98.5, S2 62.2, M 52.1, H17 39.7, Q2 34.2, T 33.2 |
| Run directory, peak | 170.0 GiB (generated data 147.8 GiB) |
| Raw archives | 95.4 GiB |
| Free space to provide | about 270 GiB in total |

## 5. Isolation

Production jobs and the launcher ran under `bubblewrap` with the network, IPC, PID and UTS namespaces unshared and the root file system read-only. Inside the sandbox the release tree, the raw archive directory, the wheelhouse and the system runtime are read-only, and only the run directory is writable. The sandbox hides the delivered results: `replication/stored_results`, `replication/paper/{ledger,tables,figures}`, `paper/build`, `ledger_ci_macros.tex`, `ledger_numeric_reference.json` and `numeric_reconciliation.json` are empty or unreadable for every stage except `comparison`. The private research repository and all other directories are absent.

| Item | Measured |
|---|---:|
| Jobs traced (`strace -f` with a seccomp filter, 179.6 million events) | 3,458 |
| Jobs with a clean trace | 3,455 |
| Jobs flagged by the trace checker | 3 |
| Deliberate access attempts in the sandbox self-test (private tree, delivered results, writes into the release and raw trees) | 136, all refused |

The three flagged jobs:

- One attempt of stage L read the delivered numeric reference file while hashing its sources. The file was removed from that stage's inputs, and the rerun of L is clean.
- One job of stage `cumret` tried to write a font cache below the read-only software prefix. Every attempt returned an error and no write succeeded.
- One launcher dry run issued `stat` probes of the previous release directory.

No production job opened a delivered numeric file successfully. Stat probes of unreadable placeholders (29,623) and listings of empty hidden directories (269,331) returned no content. The wrapper script, the module initialisation and Slurm run outside the sandbox before the payload starts. No separate unprivileged account was used.

## 6. Comparison with the delivered results

The comparison rules normalize run paths before comparing, and they treat the draw-counter cells (stored blank, rebuilt 9999) and the registry provenance text cells as informational: these are listed separately and not counted as failed. The table below lists the cells of the executed run by the class they had when it was compared.

The `comparison` stage compared 1,929,721 numeric and text cells from 92 delivered result files with the rebuilt files.

| | Cells |
|---|---:|
| Compared | 1,929,721 |
| Equal | 1,903,623 |
| Different | 26,098 |

The comparison covered 635,637 text cells and 1,294,084 numeric cells. The run generated 4,093 further files that have no delivered counterpart; they are listed in `comparison.json` and were not compared.

All 26,098 differing cells, by kind:

| Kind | Cells | Largest absolute difference | Largest relative difference |
|---|---:|---:|---:|
| Bootstrap interval endpoints (`ic_metrics/period_metrics.csv`) | 2,563 | 1.3e-9 | 1.9e-8 |
| OLS and leg interval endpoints (R-squared, delta R-squared and leg intervals in 7 result files) | 2,767 | 1.1e-11 | 4.2e-10 |
| Other interval endpoints (correlation and basis-point return intervals) | 10,139 | 3.4e-10 | 1.8e-8 |
| Point estimates and statistics at float level (`ols_groups`, `ic_metrics`, `role_lags`, `slopes_direct`, `general23` and others) | 9,017 | 6.4e-10 | 2.1e-7 |
| Run diagnostics (wall time, peak memory, fit-call counter, rounding-error maxima; `models_pruning/acceptance_summary.csv`) | 7 | 1,488 (fit calls 16,368 versus 14,880) | 0.99 |
| Run location inside a row key (`data_summary/coverage_source_rows*.csv`: the delivered key holds `${FIN516_DATA_DIR}`, the rebuilt key the absolute run path) | 1,491 | not numeric | not numeric |
| Draw counter, delivered blank and rebuilt 9999 (`final23_diag/funding_ols_h5.csv`, `tree_group_retrain.csv`) | 104 | not numeric | not numeric |
| Provenance text, `.html` evidence name versus `.txt` (`binance_fees/evidence/source_registry.json`) | 10 | not numeric | not numeric |
| Total | 26,098 | | |

Largest differences over all numeric cells other than the 7 run diagnostics: 1.3e-9 absolute and 2.1e-7 relative. The largest relative difference is a value of 5.8e-4 that differs by 1.2e-10.

Of the 1,491 run-location cells, 1,480 are keyed cells that appear once under the delivered key and once under the rebuilt key; after the path prefix is normalised, all 740 cell pairs hold equal values, except 74 `source` text cells that differ only in the path. The other 11 are the `path` column of `coverage_source_rows_2026.csv`.

Results of the cell checks:

- No estimator-level disagreement exists. Every differing numeric cell outside the 7 run diagnostics differs by at most 1.3e-9 in absolute terms.
- No count or identifier differs. The only integer-valued difference is the fit-call counter among the run diagnostics. Cells under the run-location keys are equal after the path prefix is normalised, and the 104 draw-counter cells and 10 registry cells are provenance fields.
- No neural-network cell differs: 37,882 cells, 0 differences, including text cells.

## 7. Paper layer

The paper was rebuilt from the stored results with `replication/rebuild.py --mode stored` on the repository tree and compared with a fresh compilation of the committed paper sources:

| Item | Result |
|---|---|
| PDF pages | 36 (main text and references end on page 14) |
| Pages with text differences | 0 |
| Changed pixels, all 36 pages at 144 dpi | 0 |
| Figures (11) with changed pixels | 0 |
| Table differences | 0 |
| Ledger differences | 0 |
| Number macros regenerated | 1,973 |
| Ledger keys used by the paper sources | 720 |
| Of these, missing from `ledger_specs.json` (1,783 entries) | 0 |

The SHA256 of the shipped `paper/build/main.pdf` is `f686fe83e2743c59a5ae737dfb8f0f5479ccb30d6ae3e2a04bbf6776caf975ca`. PDF metadata differs between builds, so rebuilt PDFs are compared by page count, text and rendered pages, not by file hash.

Ledger comparison from the raw-data run, per key (the ledger does not depend on the manuscript layout). For each key the value, the lower interval endpoint and the upper interval endpoint are compared; the key is placed in the class of its largest difference:

| Item | Count |
|---|---:|
| Delivered ledger keys | 1,685 |
| Of these present in the rebuilt ledger | 1,685 |
| Equal (identical text, or the same number written differently) | 1,617 |
| Equal to an absolute or relative 1e-12 | 34 |
| Equal to an absolute 1e-9 plus a relative 1e-8 | 34 |
| Keys outside these bounds | 0 |
| Keys only in the rebuilt ledger | 98 |

## 8. Reproducing the figures

On a Slurm cluster with outbound network access on the login node (requirements: [README](../README.md#requirements)):

```bash
bash replication/run_all.sh --workdir /path/to/large/disk/fin516 --detach
bash replication/run_all.sh --workdir /path/to/large/disk/fin516 --status
```

Provide about 270 GiB of free space (95.4 GiB of raw archives and about 170 GiB for the run directory). The same command resumes an interrupted run.

The figures of this report come from these files below `<workdir>/run`:

| Figure | File |
|---|---|
| Receipts, tasks, elapsed times and requested CPUs | `work/receipts/*.json`, `work/submission.json`, `work/job_index.json` |
| Raw archive verification | `work/logs/R.0.0.0.log` |
| Cell comparison | `work/comparison/report.txt`, `comparison.json`, `cells.csv.gz` |
| Paper comparison | `work/comparison/paper_precision.txt`, `work/pdf_comparison/comparison.json` |
| Isolation traces | the trace evidence of the sandboxed launcher |

Summarise the cell comparison again with:

```bash
python replication/code/06_paper_assets/summarize_comparison.py <workdir>/run/work/comparison/cells.csv.gz
```

The stored-results rebuild of section 7 runs inside a Slurm allocation:

```bash
python replication/rebuild.py --mode stored --output /path/to/new/empty/dir
```
