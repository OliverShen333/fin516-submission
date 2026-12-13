# Historical prerequisites and descriptive analysis


The adapter is `replication/code/driver_v8/pipeline.py`. Run it inside an
allocated Slurm job, after data stage F succeeds, with all FIN516 writable roots set.
It does not submit jobs. The commands below remain the serial reference.
The integrated launcher uses `pipeline/historical.py` and the task list in
`pipeline/adapters.py`. Each window retains the full input calendar. H9 groups
the three horizons of each held-out period together. C schedules convergence
months separately, waits for their daily files before period calculations,
and waits for monthly consistency files before statistics. H4 and C each
finish with a dependent merge. H8 and H9 have no stage-wide reduction.

```
python replication/code/driver_v8/pipeline.py --stage H4
python replication/code/driver_v8/pipeline.py --stage H8
python replication/code/driver_v8/pipeline.py --stage H9
python replication/code/driver_v8/pipeline.py --stage C
```

For each command `--smoke --months 2021-01` selects one validation window with
the original full horizons/layers/estimators. Smoke still requires 2020-01
through 2021-01 events and lags. `FIN516_TASK_JSON` may instead contain
`{"stage":"H9","months":["2021-01"],"smoke":true}`. Defaults preserve all
60 validation months and require a complete calendar for production reductions.
Smoke C writes monthly IC, composition, collinearity and convergence outputs;
it intentionally does not claim to produce the full-calendar regime panel.

Inputs are newly produced `data:derived/signal_dataset_v1/dev/{month}.parquet`,
`lockbox_2025/{month}.parquet`, `lags_v3/{month}.parquet`,
`lags_v4/{K5,K1}/{month}.parquet` and `lags_v4/qc/{month}.json`.
`missing_v4/build_lags_v4.py MONTH_INDEX` constructs causal K5/K1 lags from
data stage paired feature prices, events and strict v3 lags; data stage F calls it before H4.
It needs the adjacent months' 320 prior/60 next seconds when present. Historical
lags, targets and eligibility retain their original column names and dtypes.

H4 builds `wf_v3_fast` main/strict predictions and `wf_v3_all/summary`, then
`wf_v4_{K5,K1}/{tasks,summary,timing}` and
`results:2026-12-01_missing_data_rule/tables/{sample_funnel,sample_reconciliation,
zero_return_share,r2_by_target_age,conclusions_compare,conclusions_compare_long}.csv`.
The legacy comparison is fitted anew rather than supplied as event IDs or tables.
H8 builds the historical three-layer `wf_v8_{perp,spot}_dom` and separate
full-layer `wf_v8_{perp,spot}_dom_full` outputs, preserving the historical
within-group training sample and the 5,000-training-event skip rule.
H9 builds `wf_v9_K5S_roll`; full mode additionally builds the expanding and
leave-one-period-out predictions consumed by regime and stability diagnostics.

Prediction filenames are `tasks/{month}_h{h}_main_preds.parquet`; v3 also emits
`strict_preds.parquet`. `event_id` is unique within a month/horizon/file, metadata
retains its input type, and predictions/actuals named `Y_{cs,cp}_{norm,bps}_*`
are float32. H4/H9 additionally retain `Y_diff_norm_*`; H9 records `start`,
`driver`, `D`, and `act_common`. H4 horizons are 1/5/10/30/60, H9 1/5/60.
Metrics CSV keys are rule/horizon/target/layer/test_month with exact integer
n_train/n_test; coefficient CSV keys also include term, with float64 coef/hc1_se.
H9 unrequested coefficient outputs are empty CSVs, as in the historical source.
The full-group H8 outputs are additional refits and do not replace base outputs.

C builds IC and monthly consistency sufficient statistics and full reductions,
regime variation tables, collinearity diagnostics/group-removal tables,
`2026-12-03_convergence_monthly/tables/{monthly,period,overall,composition}.csv`,
and `2026-12-03_regime_events/tables/monthly_panel.csv` and event-window tables.
IC tables use period/month/horizon/driver/D_bin/role/scale/metric keys;
convergence tables use period/month/horizon/driver/D_bin keys. Both retain
sample counts, seeded day-block confidence intervals and small-cell flags.
The event registry and expected directional signs under `events_v12/inputs`
are versioned protocol inputs, with no estimated response values.

Before imports create `data:derived/signal_dataset_v1` and the result directories
`2026-12-02_{regime_variation,monthly_consistency,ic_metrics,driver_asymmetry}`
with `parts`, `tables` and driver `qc` children. The adapter creates these parents
itself. The remaining dated table parents are created by their producers.
Frame CSV/Parquet serialization uses temporary files and atomic replacement,
with resolved output paths checked against configured writable roots. Diagnostic
JSON/NPZ files retain their historical writers; launcher receipts must be emitted
only after complete successful stage execution. Partial runs need a fresh root
until receipt-aware per-task resume is integrated by launcher.

Use two BLAS/OpenMP/MKL threads for historical parity: recovered January H4/H9
timing records and H8 submission scripts record two CPUs. The initial one-thread
smoke showed a few one-ULP float32 differences and is retained as failed evidence.
Initial full singleton allowances: H4 2 CPUs/12 GiB/4 hours, H8 2 CPUs/12 GiB/3
hours, H9 2 CPUs/12 GiB/4 hours, C 2 CPUs/12 GiB/4 hours. These full-calendar
allowances are estimates; per-command `/usr/bin/time -v` logs go to work:logs/historical stage.
No tree or neural estimator is used by H4/H8/H9.

Source changes preserve estimator equations, purge, clipping, missing indicators,
target definitions and RNG seeds. Fitters now guard main execution for ordinary
imports, configured paths replace account paths, nested parents are initialized,
and public helper imports are qualified to avoid `common` module collisions.
The special January overwrite authorization exception in build_lags was removed:
all months now require an absent destination. Collinearity prepare imports shipped
helpers instead of regenerating Python files in the checkout. Convergence bridge
production computes from new events/lags only; comparison to historical EDA was
removed from that production command and belongs in explicit acceptance.

Tests: `python -m unittest discover -s replication/tests/window_pipeline -p test_closure.py`;
under Slurm also run test_atomic.py and
`python replication/tests/window_pipeline/compare_window.py --new NEW_SIGNAL_ROOT
--reference REFERENCE_SIGNAL_ROOT --month 2021-01 --output comparison.json`.
The acceptance checker demands exact prediction arrays/IDs/counts and
atol=1e-9, rtol=1e-8 for metrics/coefficients. It reports every mismatch without
changing baselines. The reference root is accepted only by the comparison tool.

Integration requests: launcher must register every new source-map file in driver_v8,
regime_v9, ic_v11, monthly_v10, missing_v4/{signal_wf_v3_fast,aggregate_v3}.py,
convergence_v12/finalize.py and events_v12/analysis2.py. trading stage/robustness stage own replacement of
their external exec/AST loaders; normal imports can use
`replication.code.regime_v9.common`, `.signal_wf_v9`, `.composition`,
`replication.code.driver_v8.analyze`, `.refit`, and IC/monthly common modules.
robustness stage must route its legacy-table comparisons to newly generated regime outputs.
Final data stage-generated acceptance, full-calendar reductions and independent blank-run
proof remain required; development-reference smoke alone establishes none of them.

The final acceptance runner is `replication/tests/window_pipeline/run_pipeline_window.py`:

```
python replication/tests/window_pipeline/run_pipeline_window.py --input-data "$FIN516_DATA_DIR" --run-root "$W3_ACCEPTANCE_ROOT" --month 2021-01 --reference-data "$REFERENCE_SIGNAL_ROOT"
```

Run it in Slurm with two CPUs and 12 GiB. The input root must contain data stage-generated
events, v3/K5/K1 lags and lag-QC records for all thirteen months. The runner rejects
upstream links escaping that root, hashes all inputs, and links only those files
into a fresh historical stage data root. It runs H4/H8/H9/C sequentially and records stage logs,
wall/RSS files and provenance. Only the final explicit comparison subprocess may
read REFERENCE_SIGNAL_ROOT. `--preflight-only` checks existence/containment without
hashing or starting numerical work and is safe outside Slurm.

For a bounded target calendar set `FIN516_TARGET_END_MONTH` to its final month;
the acceptance runner sets it automatically to the validation month. Eligibility
then excludes targets after that known calendar endpoint. Full production keeps
the historical 2025-12 default. A bounded January 2021 smoke lacks the February
seconds used by the original full-calendar h60 reference. The comparison tool's
`--target-end-month` option filters reference prediction IDs to the same endpoint
and compares their arrays exactly. If filtering changes the validation sample,
the report explicitly lists the original CSV's noncomparable validation metric
columns, compares training fields and coefficients, verifies the new SSE/SST/R2
identity and records metrics derived from the compared serialized predictions.
It does not claim those old full-calendar CSV validation values are unchanged.
`compare_full_refits.py --data NEW_SIGNAL_ROOT --output full-refits.json` verifies
that both H8 full refits preserve all overlapping base prediction columns at
every horizon. `run_pipeline_window.py --verify-only` rehashes the upstream files
against its recorded inventory and fails on any mutation.
