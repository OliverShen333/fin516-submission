# Raw archives to paper: stage interface v2

Path A replays shipped results. Path B computes from raw archives in an empty run.
The full Path B graph below is a contract, not a claim of completed validation.

All paths below are relative to these configured roots: `raw:` =
`FIN516_RAW_DIR` (read only), `data:` = `FIN516_DATA_DIR`, `results:` =
`FIN516_RESULTS_DIR`, `work:` = `FIN516_WORK_DIR`, and `paper:` =
`FIN516_PAPER_DIR`. `FIN516_RAW_ROOT` is accepted as an alias for RAW_DIR;
conflicting aliases fail. No stage may read shipped results during Path B.
The launcher sets all writable roots beneath the supplied run root by default.

| Stage | Owner of schema and adapter | Inputs / dependencies | Outputs (root-relative) | Task list / array rule |
|---|---|---|---|---|
| init | launcher | fresh run root | work:logs, tasks, receipts; all declared output parents | singleton |
| environment | launcher | init; repository lock | work:environment; work:environment.json | singleton |
| R inventory | data stage | environment; raw: supplied ZIPs and receipts | data:manifests/raw_inventory.json | singleton |
| D prices | data stage | R | data:derived/all_months_v1/prices/{month}/{spot,perp}.parquet; constructor manifests | ordered month task list, 83 full / 13 model-smoke input months |
| DA archive_daily | data stage | R | data:derived/full_trade_audit_v1/{market}_{month}_daily.csv | market/month list, 166 full / 26 model-smoke input tasks |
| funding | data stage | R | data:derived/stage3_funding_v1; 2026 settlements | singleton ordered constructor |
| E features | data stage | D | data:derived/stage2_rms_full_v1/features/{month} | month list |
| E catalogue | data stage | every E features task | data:derived/stage2_rms_full_v1/catalogues; results:catalogue_summary.json | exactly one chronological task; never an array |
| E outcomes | data stage | E catalogue; D | data:derived/stage2_rms_full_v1/outcomes/{month} | month list |
| F features | data stage | D; E outcomes; funding | data:derived/stage3_formation_v1; stage3_continuous_v1; signal_dataset_v1/{dev,lockbox_2025,lags_v4/K5,lags_v4/K1}; 2026 datasets/lags | singleton orchestrator until owner provides disjoint task list |
| H4 historical_v4 | historical stage | F | data:derived/signal_dataset_v1/wf_v4_K5; wf_v4_K1; results:2026-12-01_missing_data_rule/tables | owner task list (fit/reduction subgraph) |
| H8 driver_v8 | historical stage | F | data:derived/signal_dataset_v1/wf_v8_* (both driver groups and full/base refits) | owner task list |
| H9 regime_v9 | historical stage | F | data:derived/signal_dataset_v1/wf_v9_K5S_roll | owner task list |
| C descriptions | historical stage | F; H4; H8; H9 | results:2026-12-02_{ic_metrics,collinearity}; 2026-12-03_{regime_events,convergence_monthly} | singleton orchestrator |
| H13 selection_models | model stage | F; H9 | data:derived/signal_dataset_v1/wf_v13_main; selection JSONs; results:2026-12-03_models_pruning/tables (including acceptance_summary.csv) | singleton selection/fit/reduction orchestrator |
| H16 lasso | model stage | F; H13 | data:derived/signal_dataset_v1/wf_v16_lasso | owner task list |
| H17 legacy_mlp | model stage | F; H13 | data:derived/signal_dataset_v1/wf_v17_mlp | owner task list |
| G general_features | general-model stage (data stage inputs) | D; E outcomes; F | data:derived/general_dataset_v2_K5S and required predecessors | owner task list |
| H18 general_v18 | general-model stage | G; H13 | data:derived/signal_dataset_v1/wf_v18_unified/preds and predecessors | owner task list |
| M final_models | model stage | F; H13; H16; H17 | data:derived/signal_dataset_v1/wf_v21_final23; results:2026-12-05_final23_models/tables (including feature_loss_summary.csv) | singleton selection/freeze/fit/reduction orchestrator |
| GM general_models | general-model stage | G; H18; M | data:derived/signal_dataset_v1/wf_v23_general23; results:2026-12-05_{general23,gmlp23}/tables | singleton orchestrator |
| FE fees | data stage | environment; versioned fee evidence | results:2026-12-04_binance_fees/{tables,evidence} | singleton; no network |
| T trading | trading stage | D; F; M; FE | data:derived/signal_dataset_v1/wf_v24_delay23; results:2026-12-05_delay23/tables; 2026-12-05_net_returns_grid/tables; 2026-12-05_delay23_monthly/tables | singleton cache/fit/reduction orchestrator |
| O oos2026 | trading stage | D; E outcomes; F; M; GM; T; FE | data:derived/signal_dataset_v1/wf_v30_oos2026; results:2026-12-06_{oos2026_run,oos2026_desc}/tables | singleton orchestrator, 11 evaluation months; ordinary rerun provenance |
| Q1 referee1 | robustness stage | F; M; T; O | data:derived/wf_v33_referee_pkg1; results:2026-12-06_referee_pkg1/tables | owner task list |
| Q2 referee2 | robustness stage | F; H4; H8; H9; M; GM; O; S1; MD; O_descriptive | data:derived/wf_v34_referee_pkg2; results:2026-12-06_referee_pkg2/tables; 2026-12-07_ols_groups/tables | owner task list |
| MD model_diagnostics | robustness stage | F; M; O; Q1 | results:2026-12-05_final23_diag/tables; 2026-12-04_feature_attribution | owner task list |
| S1 stability | robustness stage (model stage replacement tables) | F; H4; H8; H9; H13; H16; H17; M | data:derived/signal_dataset_v1/{wf_v26_supp23,wf_v28_rerun23_lead}; results:2026-12-05_{rerun23_models_features,rerun23_lead_stability,supp23_horizon_composition}/tables | singleton orchestrator |
| S2 sensitivity | robustness stage | F; M; O; Q1; Q2; MD; H8; H9 | results:leg_data, scale_diag, lead_d_base, block_sens, sensitivity, ratio_robust, od_interact, role_lags, event_def_sens, ffill_entry, pred_fall, p2_spotled, zero_share, binance_tick (dated directory names preserved) | singleton orchestrator |
| DS data_summary | data stage | D; DA; E catalogue; F; H9; O | results:2026-12-06_data_summary; 2026-12-01_research_overview/data; paper:ledger/funding_stats.csv | singleton ordered summary pipeline |
| replacement models | model stage | C; M; H16; H17 | model replacement tables and diagnostics | ordered owner steps |
| O-post | trading stage | O; MD; S1; C | OOS reference/diagnostic/composition/consistency outputs | singleton |
| O descriptive | trading stage | O-post; S1; C | results:2026-12-06_oos2026_desc/tables | singleton |
| cumulative returns | trading stage | T; O | results:2026-12-06_cumret/tables | singleton |
| literal claims | integrated smoke | every required numerical producer | results:claim_checks.json | singleton; every empirical binding checked |
| L ledger | paper stage | all result producers | paper:ledger (new values, CIs, macros and provenance) | singleton |
| A assets | paper stage | L; all result producers | paper:figures; paper:tables | singleton |
| PDF paper | paper stage | A; public manuscript/bibliography | paper:build/main.pdf | singleton |
| comparison | paper stage | PDF; all generated numerical outputs; explicit retained reference | work:comparison (per-cell tolerances, PDF diffs) | singleton |

`pipeline/stages.json` is the executable DAG. All owner adapters are registered. Unsupported bounded-calendar stages produce actionable failure reports and no success receipt. The launcher
never assumes a model array length: an owner supplies an explicit JSON task list
and one command vector per task. Until that split is registered, the stage is
one orchestrator job, not an array with guessed dimensions. Monthly and
market/month lists are generated from the requested month range. Array bounds
are always `0..len(tasks)-1`, capped by `--max-running`. Selection, freeze and
reductions must remain ordered inside an orchestrator or become separate DAG
nodes before parallel execution. No two tasks may own the same output.

## Adapter registration contract

Owners send launcher a repository-relative adapter path, task-list schema, concrete
outputs, additional parent directories, CPU/memory/time and smoke evidence.
Commands are argv arrays, never shell snippets. The runtime exports the roots,
`FIN516_MODE=rerun`, `FIN516_TASK_ID`, `FIN516_TASKS_FILE` and `FIN516_TASK_JSON`. An adapter must not
submit nested jobs, return before its outputs complete, read old caches, or copy
stored values. Use bounded smoke tasks with distinct receipts; diagnostic
training cannot emit production receipts. Preserve original constructor names
and exact schema columns; each owner documents dtypes/keys in its stage contract.

On resume, an inactive, partially completed array keeps its full task list
and original indices. Only indices without a validated success receipt are
submitted. Invalid receipts stop the launch. A stage marked stale instead
submits every index. Dependency checks distinguish unchanged retained receipts
from new receipts, which must match the submitted job and current source.

Receipts are atomic JSON, one per stage/task, and bind input-receipt hashes,
per-stage numerical source, infrastructure source, lock and config hashes and the hashes of the files the task owns (FULL_RUN.md, receipt outputs and source binding). Missing prerequisites fail. Resume
may only reuse receipts from this run with matching hashes. Float comparisons:
OLS/analytic `atol=1e-9, rtol=1e-8`; funding `atol=1e-12`; IDs/counts exact;
NN provisional metric `atol=0.001, rtol=0.005` with architecture/rounding review;
seeded CI endpoints 0.001 correlation / 0.01 bp, no blanket ratio tolerance.
Identical locked repeats should be exact. A smoke is not full-paper acceptance.

For within-run deterministic analytic table checks, `analytic.close` tests each
cell against `abs(new-old) <= atol + rtol * max(abs(old), abs(new))` (defaults
above). A larger stage allowance is retained. The logged absolute error may
exceed the absolute component; use the cell verdict, not a maximum error gate.
Missing positions must match. Keys, strings, integers and counts are exact.
This rule does not change delivered-reference or explicit precision checks.

The frozen digest of `descriptive.py` records that its within-run comparison uses the shared symmetric tolerance. The
estimators, splits, selection rules, samples, seeds and analytical outputs are
unchanged. The rerun guard still verifies every listed file and the same
training window and purge interval. Amendment metadata is not a waiver.

Initialization creates every registered output parent before imports. Each
adapter must declare nested import-time output parents before integration.
Atomic file creation is the producer's responsibility. The final blank run must
hide all historical derived data and bundled results from numerical stages.

Integration details, stage costs, exact full command and bounded-calendar limitations are in [FULL_RUN.md](FULL_RUN.md). The executable task graph takes precedence over the abbreviated stage table. O prediction/direct tables run before Q1 and MD. O-post follows MD/S1/C. Q2 follows O descriptive. Full model stage selection/freeze/reducers are singleton phases and model windows are disjoint arrays. general-model stage and robustness stage retain their explicit task dependencies and thread settings. Shared method settings are read from protocol.json by both numerical stages and ledger recomputation.
