# Stage interface

The pipeline computes from the raw archives in an empty run. This page describes the interface of a stage: the roots it reads and writes, its inputs and outputs, its receipts and the source binding. [FULL_RUN.md](FULL_RUN.md) describes how the launcher is invoked.

## Roots

All paths below are relative to these configured roots: `raw:` = `FIN516_RAW_DIR` (read only), `data:` = `FIN516_DATA_DIR`, `results:` = `FIN516_RESULTS_DIR`, `work:` = `FIN516_WORK_DIR` and `paper:` = `FIN516_PAPER_DIR`. `FIN516_RAW_ROOT` is accepted as an alias for `FIN516_RAW_DIR`; conflicting aliases fail. The launcher sets every writable root below the run root by default. No stage reads the stored results during a run, except `comparison`, which compares the generated outputs with them.

## Stages

[stages.json](stages.json) is the executable registry: it lists the stages, their dependencies, output parents and resources. The table below summarises it. The dependencies are the direct ones of `stages.json`. "Tasks" is the number of tasks of the default plan (3,532 in 39 stages).

| Stage | Component | Depends on | Outputs (root-relative) | Tasks |
|---|---|---|---|---:|
| `init` | launcher | none | work:logs, tasks, receipts; all declared output parents | 1 |
| `environment` | launcher | init | work:environment; work:environment.json | 1 |
| `R` | data stage | environment | data:manifests/raw_inventory.json | 1 |
| `D` | data stage | R | data:derived/all_months_v1/prices/{month}/{spot,perp}.parquet; constructor manifests | 83 |
| `DA` | data stage | R | data:derived/full_trade_audit_v1/{market}_{month}_daily.csv | 166 |
| `funding` | data stage | R | data:derived/stage3_funding_v1; 2026 settlements | 1 |
| `E_features` | data stage | D | data:derived/stage2_rms_full_v1/features/{month} | 83 |
| `E_catalogue` | data stage | E_features | data:derived/stage2_rms_full_v1/catalogues; results:catalogue_summary.json | 1 |
| `E_outcomes` | data stage | E_catalogue | data:derived/stage2_rms_full_v1/outcomes/{month} | 83 |
| `F` | data stage | D, E_outcomes, funding | data:derived/stage3_formation_v1; stage3_continuous_v1; signal_dataset_v1/{dev,lockbox_2025,lags_v4/K5,lags_v4/K1}; 2026 datasets/lags | 219 |
| `H4` | historical stage | F | data:derived/signal_dataset_v1/wf_v4_K5; wf_v4_K1; results:2026-12-01_missing_data_rule/tables | 61 |
| `H8` | historical stage | F | data:derived/signal_dataset_v1/wf_v8_* (both driver groups and full/base refits) | 60 |
| `H9` | historical stage | F | data:derived/signal_dataset_v1/wf_v9_K5S_roll | 63 |
| `C` | historical stage | H4, H8, H9 | results:2026-12-02_{ic_metrics,collinearity}; 2026-12-03_{regime_events,convergence_monthly} | 172 |
| `H13` | model stage | F, H9 | data:derived/signal_dataset_v1/wf_v13_main; selection JSONs; results:2026-12-03_models_pruning/tables (including acceptance_summary.csv) | 98 |
| `H16` | model stage | F, H13 | data:derived/signal_dataset_v1/wf_v16_lasso | 135 |
| `H17` | model stage | F, H13 | data:derived/signal_dataset_v1/wf_v17_mlp | 124 |
| `G` | general-model stage (data stage inputs) | F | data:derived/general_dataset_v2_K5S and required predecessors | 72 |
| `H18` | general-model stage | G, H13 | data:derived/signal_dataset_v1/wf_v18_unified/preds and predecessors | 60 |
| `M` | model stage | H13, H16, H17 | data:derived/signal_dataset_v1/wf_v21_final23; results:2026-12-05_final23_models/tables (including feature_loss_summary.csv) | 125 |
| `GM` | general-model stage | G, H18, M | data:derived/signal_dataset_v1/wf_v23_general23; results:2026-12-05_{general23,gmlp23}/tables | 196 |
| `FE` | data stage | environment | results:2026-12-04_binance_fees/{tables,evidence} | 1 |
| `T` | trading stage | D, F, M, FE | data:derived/signal_dataset_v1/wf_v24_delay23; results:2026-12-05_delay23/tables; 2026-12-05_net_returns_grid/tables; 2026-12-05_delay23_monthly/tables | 225 |
| `O` | trading stage | D, E_outcomes, F, M, GM, T, FE | data:derived/signal_dataset_v1/wf_v30_oos2026; results:2026-12-06_{oos2026_run,oos2026_desc}/tables | 14 |
| `Q1` | robustness stage | F, M, T, O | data:derived/wf_v33_referee_pkg1; results:2026-12-06_referee_pkg1/tables | 22 |
| `replacement` | model stage | C, M, H16, H17 | model replacement tables and diagnostics | 208 |
| `S1` | robustness stage (model stage replacement tables) | F, H4, H8, H9, H13, H16, H17, M, replacement | data:derived/signal_dataset_v1/{wf_v26_supp23,wf_v28_rerun23_lead}; results:2026-12-05_{rerun23_models_features,rerun23_lead_stability,supp23_horizon_composition}/tables | 145 |
| `MD` | robustness stage | F, M, O, Q1 | results:2026-12-05_final23_diag/tables; 2026-12-04_feature_attribution | 287 |
| `O_post` | trading stage | O, MD, S1, C | OOS reference/diagnostic/composition/consistency outputs | 1 |
| `O_descriptive` | trading stage | O_post, S1, C | results:2026-12-06_oos2026_desc/tables | 1 |
| `Q2` | robustness stage | F, H4, H8, H9, M, GM, O, S1, MD, O_descriptive | data:derived/wf_v34_referee_pkg2; results:2026-12-06_referee_pkg2/tables; 2026-12-07_ols_groups/tables | 166 |
| `DS` | data stage | D, DA, E_catalogue, F, H9, O, H4, O_descriptive | results:2026-12-06_data_summary; 2026-12-01_research_overview/data; paper:ledger/funding_stats.csv | 1 |
| `S2` | robustness stage | F, M, O, Q1, Q2, MD, H8, H9, DS | results:leg_data, scale_diag, lead_d_base, block_sens, sensitivity, ratio_robust, od_interact, role_lags, event_def_sens, ffill_entry, pred_fall, p2_spotled, zero_share, binance_tick (dated directory names preserved) | 650 |
| `cumret` | trading stage | T, O | results:2026-12-06_cumret/tables | 1 |
| `claims` | claim checks | C, M, GM, T, O, Q1, Q2, MD, S1, S2, DS, O_post, O_descriptive, cumret | results:claim_checks.json | 1 |
| `L` | paper stage | claims | paper:ledger (new values, CIs, macros and provenance) | 1 |
| `A` | paper stage | L | paper:figures; paper:tables | 1 |
| `PDF` | paper stage | A | paper:build/main.pdf | 1 |
| `comparison` | paper stage | PDF | work:comparison (per-cell tolerances, PDF diffs) | 1 |

## Tasks and arrays

A task list is explicit: each stage supplies its tasks as JSON and one command vector per task, and the launcher never assumes an array length. Monthly and market/month lists are generated from the requested month range. A stage without a task list is one orchestrator task. Array bounds are `0..len(tasks)-1`, split into groups of `--max-array-tasks`. Selection, freezing, chronological catalogue construction and reductions are ordered inside an orchestrator or are separate nodes, and no two tasks own the same output. The catalogue (`E_catalogue`) is one chronological task and never an array.

## Adapter contract

An adapter is a repository-relative module that expands a stage into tasks. It declares the task-list schema, the concrete outputs, any additional parent directories and the CPU, memory and time of each task. Commands are argument arrays, never shell snippets. The runtime exports the roots, `FIN516_MODE=rerun`, `FIN516_TASK_ID`, `FIN516_TASKS_FILE` and `FIN516_TASK_JSON`.

An adapter does not submit nested jobs, does not return before its outputs are complete, does not read old caches and does not copy stored values. Initialization creates every registered output parent before imports run, and an adapter declares nested output parents that its code writes at import time. Atomic file creation is the responsibility of the producer. Constructor names and exact schema columns are preserved; each stage directory documents the dtypes and keys of its tables.

## Receipts

A receipt is an atomic JSON file, one per task. It binds the hashes of the input receipts, the per-stage numerical source, the infrastructure source, the lock and configuration, and the hash of every file the task owns (see [FULL_RUN.md](FULL_RUN.md) for receipt outputs and source binding). A failed task has no success receipt. A prerequisite without a matching receipt fails the task, and a resumed run reuses only receipts of the same run with matching hashes. A bounded smoke run writes receipts that are labelled as smoke receipts.

On resume, an inactive, partially completed array keeps its full task list and original indices. Only the indices without a validated success receipt are submitted. An invalid receipt stops the launch. A stage marked stale submits every index. The dependency check distinguishes receipts retained from an earlier launch from receipts written by the job the launcher submitted, which must also match the current source.

## Tolerances

Comparisons with the stored results use the single rule set described in [TOLERANCES.md](../code/06_paper_assets/TOLERANCES.md). Checks inside a run that compare two computed tables use `analytic.close`: a cell passes when `abs(new - old) <= atol + rtol * max(abs(old), abs(new))` with `atol=1e-9` and `rtol=1e-8`, and a larger tolerance declared by a stage is kept. Missing positions must match, and keys, strings, integers and counts are compared exactly. The verdict is the per-cell test, not a maximum error. These checks do not change the comparison with the stored results.

The within-run comparison of `oos2026/descriptive.py` uses the same symmetric tolerance. The rerun guard of the `oos2026` stage still verifies every pinned file and the same training window and purge interval.

## Method settings

The shared method settings (12 training months, a 3,600-second purge and three-day monthly blocks) are read from [protocol.json](protocol.json) by the numerical stages and by the ledger recomputation.

## Order of the late stages

`O` writes the prediction and direct tables before `Q1` and `MD`. `O_post` follows `O`, `MD`, `S1` and `C`, and `O_descriptive` follows `O_post`. `Q2` follows `O_descriptive`. The executable task graph takes precedence over the abbreviated table above.
