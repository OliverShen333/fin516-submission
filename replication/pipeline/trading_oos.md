# trading stage trading and previously evaluated 2026 holdout


The adapter is `replication/code/04_trading/run_stage.py`. It runs synchronously
inside an existing Slurm allocation and never submits nested jobs. Commands are
argv arrays beginning with the locked Python interpreter and that script.
`FIN516_MODE=rerun` is the normal mode. Historical token evidence is documented
in `code/03_features_models/oos2026/PROVENANCE.md`; no private token or git object
is required by rerun mode.

No-argument launcher registry paths are `code/04_trading/stage_trading.py` for T,
`code/04_trading/stage_oos.py` for O prediction/direct evaluation, and
`code/04_trading/stage_oos_post.py` for O post-comparisons. All are relative to
the replication directory. Optional `FIN516_TASK_JSON` is an object with
`months: ["2026-01", ...]` and `smoke: true/false`; defaults select all 11
evaluation months. `FIN516_SMOKE=1` also selects bounded work. The adapter
sets four model threads, two net-grid threads, and one legacy-gross thread,
with NumExpr=1 and neural interop=1 as in the original numerical sources.

Inputs are the newly generated one-second feature prices, event datasets,
causal K5 lags, H13 predictions, final23 frozen architecture/tasks, and dated
fee evidence. No production command reads `stored_results`. Development tests
may accept an explicit reference path; these are not production receipts.

## Ordered tasks and graph registration

| Adapter argument | Prerequisites | Main outputs |
|---|---|---|
| `trading` | D, F, H13, M, FE | `data:derived/signal_dataset_v1/wf_v24_delay23/{cache,monthly,checks,timing,daily}`; `results:2026-12-04_gross_vs_cost`; `2026-12-05_delay23/tables`; `2026-12-05_delay23_monthly/tables`; `2026-12-05_net_returns_grid/tables` |
| `oos-core` | D, E, F, M, T | `data:derived/signal_dataset_v1/wf_v30_oos2026/{lags,prepared,A/signal,A/monthly,B/signal,B/monthly}`; evaluation provenance and input manifest under `results:2026-12-06_oos2026_run/tables` |
| `oos-tables` | oos-core, FE | Monthly signal/paired/delay metric tables, trading drill, identity checks |
| `oos-post` | oos-tables, M, robustness stage development final23 diagnostics, composition configuration | Newly generated development aggregate reference, pooled metrics, T1--T10 comparisons, feature contributions |
| `descriptive` | oos-core, H4, H8, H9, historical stage convergence, robustness stage rerun23_lead | `data:derived/signal_dataset_v1/wf_v31_oos2026_desc`; `results:2026-12-06_oos2026_desc/{reference_v2,tables}` including `range_comparisons.csv` |
| `cumret` | T and oos-core | `results:2026-12-06_cumret/tables` |

launcher must split O into prediction/tables and post-comparison nodes. robustness stage Q1/Q2/MD
can depend on prediction/tables; O post-comparison depends on development MD
and S1. Connecting the original monolithic O and MD/S1 in both directions would
create a cycle. `composition_config.json` at
`2026-12-02_regime_variation/composition_config.json` must be produced by the
historical regime/composition producer. It contains cutpoints and merged-cell
definitions and cannot be silently copied from delivered results.

The contract's monthly calibration directory needs correction: it is dated
`2026-12-05_delay23_monthly`, not `2026-12-06_delay23_monthly`. Cumulative returns
must follow O, since its last year reads O predictions.

The serial adapter remains available for comparison. The integrated launcher
uses `pipeline/trading_windows.py` for T. Each of the 72 cache months writes
its own data and checks. The 60 rolling fits wait for those caches. The legacy
gross calculations have 60 monthly workers and 20 aggregate workers. The 12
delay aggregates wait for the fits. One reducer then runs the two merges,
monthly tables and net grid in their original order. Smoke uses 13 development
months, one fit and the grid pilot.

Full O uses `pipeline/holdout.py`. Preparation builds lags and caches before
11 indexed rolling fits and one fixed-window fit. Each worker passes the full
calendar to the original sample validator and writes temporary evaluation
provenance in a separate work directory. Protocol B retains the whole test
population. The tables task writes canonical provenance and the combined
manifest after all predictions are available. Direct invocations of the
serial adapter still support `--months 2026-01 --smoke`.

## Schemas and numerical rules

Cache key: `event_id` (unique int64 within month), with string `month/day`,
int64 seconds `start`, signed `sign`, categorical `driver`, float64 `D`, and
the 26 final23 features. Cache columns `y_L_h_{cs,cp}` are signed log-basis-point
targets; `s_L_h_{cs,cp}` are signed simple returns; `g_LL_hh` denotes their
two-leg simple sum. Actual names follow `g_L1_h5`, `y_1_5_cs`, etc.
`no_entry_L1_h5` and `boundary_L1_h5` are booleans. Delay/horizon grids are
L=0,1,2 and h=1,5. L=0 is an instantaneous reference.

Monthly delay predictions are keyed by `(event_id,h)` and retain metadata plus
`g_L0/L1/L2`, the boolean availability flags, per-leg `p_L_cs/cp_O23/T23`, and
`x_O23/T23_L0/L1/L2` as two-leg prediction sums. Signal files are one month/h
per file, keyed by `event_id`; they contain physical-leg actuals, training-mean
baselines, and `Y_{cs,cp}_{norm,bps}__frozen__{O23,T23,N23}`.

Entry prices must exist at start+L. Exit prices use a backward search bounded
by the entry second. Gross sums are independent of funding-state features.
Each scenario's net mean equals gross mean minus its event-weighted fee.
The complete grid uses all eight thresholds, both horizons/models, L=0/1/2,
dated and window-specific scenarios, and all/year/fee-window groups. Counts
and IDs must match exactly; deterministic floats use atol=1e-9, rtol=1e-8;
funding arithmetic uses atol=1e-12. Full-grid hard gates are maximum delayed
positive-net cell size 85 and no delayed positive-net mean at n>=1,000.
Those full gates are not asserted on a one-month pilot.

## Resources and validation

Initial per-fit requests: 4 CPUs, 16 GiB, 2 hours for O; 4 CPUs, 8 GiB,
30 minutes for an individual delay fit; 2 CPUs, 8 GiB, 45 minutes for grid
reduction. The sequential full adapters need longer wall time than an
individual fit, or launcher must expose their explicit inner tasks as graph nodes
before using short allocations. Never reuse individual-fit requests for an
entire 60-window adapter. Measurements and job evidence are in the trading stage report;
no full run is claimed here.

`replication/tests/trading_stage_checks/test_contract.py` tests token-free rerun, historical gate,
month whitelists, hash tampering, independent sufficient statistics/medians,
fee boundaries and exact-entry/backward-exit arithmetic. Run it in Slurm with
the locked interpreter. `compare_smoke.py --actual PATH --reference PATH
--out CSV` compares either all columns of a parquet pair or pilot-grid tables.
Comparison inputs are explicit and are never read by the production adapter.

Observed development evidence (historical upstream inputs, newly computed
outputs; not a blank raw-to-paper run):

| Job | Computation | Outcome / measured cost |
|---|---|---|
| 3524511 | Seven numerical/auth tests and January 2021 grid pilot | Passed; pilot 6.06 seconds, 244,300 KiB process peak RSS |
| 3524503 | January 2026 K1/K5 lags, 13 prepared months, A delay fits | Passed; 1.88 / 9.75 / 233.65 seconds; delay process peak 1,267,904 KiB |
| 3524578 | Pilot and prepared-cache comparison | 170 grid column checks exact numerically; presentation `disclosure_label` explicitly excluded; 71 cache checks exact |
| 3524580 | Raw settlement-to-feature funding audit | 186 settlements, 31,912 events, 31,898 eligible; all identities passed |
| 3524582 | Fresh 13-month development delay cache and January 2021 fit/grid | 207.45 seconds, 1,080,664 KiB process peak; 40 prediction columns passed (max error 1.32e-12), 170 grid checks exact |
| 3524583 | January 2026 delay and K5 reference comparisons | 35 delay columns passed (max error 9.16e-13); 96 lag columns exact |
| 3524577 | Diagnostic January 2026 O23/T23 signals, both scales/horizons | 46 checks passed; 361.51 seconds, 1,704,532 KiB process peak; N23 deliberately excluded from this diagnostic |
| 3524645 | Final eight tests and atomic one-month prepare repeat | Passed; 71 repeated cache columns exact |
| 3524736 | robustness stage January 2026 perpetual/spot lead-group fits on trading stage lags | 80 column checks exact; fit times 12.47 / 6.07 seconds; using robustness stage's materialized fit helper |
| 3524733 | Fixed-window B delay fit versus rolling A's identical first window | 35 columns exactly equal; 223.42 seconds, 1,259,608 KiB process peak |
| 3524822 | Newly ported legacy gross month and one aggregate cell | 23 monthly columns exact; constructor 1.35 seconds / 620,396 KiB, aggregate 1.21 seconds / 201,136 KiB |
| 3524745 | Full January 2026 O23/T23/N23 signal, both scales/horizons | All 54 columns exactly equal to reference; 583.07 seconds, 2,143,520 KiB process peak |

The module-only environment lacks torch (probe 3524482); the shared calibration
environment subsequently recovered the 2.15.0+cpu wheel (launcher receipt). Full
signal job 3524745 is documented in the external trading stage report. Complete O
evaluator/post/descriptive reductions, the full net grid's 85-event gate, and
the independent blank run remain unverified here. Recorded process
RSS comes from `/usr/bin/time -v`; scheduler batch-step RSS is retained in the
external trading stage report and can be higher. Failed setup/comparison attempts remain
in that report instead of being discarded.
