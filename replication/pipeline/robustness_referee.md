# robustness stage: robustness, referee tables, and physical-leg diagnostics


Status: implementation port with bounded development parity evidence. This is
not a completed blank-environment acceptance run. Q2, S1 and S2 do not yet have
an integrated complete task graph. Q1 and MD have explicit proposed task lists;
their complete production execution is unverified.

## Interfaces

Use launcher's root definitions. Production reads only newly generated data/results
under the configured roots. Numerical commands require Slurm; the adapter never
submits nested jobs. Run roots, output parents and receipts belong to the
integration launcher. Set `FIN516_DATA_DIR`, `FIN516_RESULTS_DIR` and
`FIN516_WORK_DIR` explicitly. No reference-root default or private path is
present in robustness stage production code.

`code/05_sensitivity/sensitivity_registration.json` supplies logical source-map entries
for the port, including sibling kernels required by compatibility-tree imports.
Importing a script through that tree requires these entries to be installed.

| Stage | Required upstream data/results | Principal outputs |
|---|---|---|
| Q1 | F, M event predictions; T monthly returns and net-grid tables | `data:derived/wf_v33_referee_pkg1/{predictions,parts,checks,timing}`; `results:2026-12-06_referee_pkg1/tables/{A_baselines,B_formation_decomposition,B_edge_cases,C1_bridge,C2_breakeven,C3_capacity}.csv` |
| Q2 | F, H4/H8/H9, M, GM, O; S1 lead period schemas | `data:derived/wf_v34_referee_pkg2/{lead,panel,horizon,trees,general_cache,general_tree,general_mlp}`; `results:2026-12-06_referee_pkg2/tables/{A_lead_2026,B_monthly_2026,C_group_retrain_2026,D_general_2026,E_horizon_2026,E_horizon_final23_disambiguation}.csv` |
| MD | F and M; Q2 and O for OLS-group comparisons | `data:derived/signal_dataset_v1/wf_v22_final23_diag`; `results:2026-12-05_final23_diag/tables/{pooled_oos_attribution,tree_group_retrain,funding_ols_h5}.csv`; `results:2026-12-07_ols_groups/tables/{A_ols_group_removal,B_ols_fine_removal,C_ols_only_models}.csv` |
| S1 | F, H4/H8/H9 including leave-one-period-out, M; replacement statistics from model stage | `data:derived/signal_dataset_v1/{wf_v26_supp23,wf_v28_rerun23_lead}`; dated `supp23_horizon_composition` and `rerun23_lead_stability` result tables |
| S2 | Above stages, O, T, data summaries | Dated leg_data, scale_diag, lead_d_base, block_sens, sensitivity, ratio_robust, od_interact, role_lags, event_def_sens, ffill_entry, pred_fall, p2_spotled, zero_share, binance_tick results |

Q1 uses `derived/wf_v33_referee_pkg1`, directly below `derived`, rather than
below `signal_dataset_v1`. This is the actual original writer/consumer location
and requires correction in launcher's initial contract. Q2 uses the same parent-level
layout. Add `results:2026-12-07_lead_ic2026` and `results:2026-12-06_ic2124` as
explicit predecessors of lead controls and spot-fall closeout respectively.

## Commands and ordering

Proposed task list, without numerical execution:

```sh
python replication/code/05_sensitivity/tasks.py --stage Q1
python replication/code/05_sensitivity/tasks.py --stage MD
```

Execute one declared task inside its assigned Slurm job:

```sh
python replication/code/05_sensitivity/tasks.py --stage Q1 --task Q1.fit.0
```

The schema is `{schema_version,stage,tasks}`; each task has `id`, `depends_on`,
repository-relative script plus arguments in `argv`, environment overrides in
`env`, and root-qualified principal `outputs`. No shell command strings are
accepted. Task-list validation checks unique IDs, predecessor ordering and
nonoverlapping declared output ownership. launcher must attach receipts and split or
bound long phases using measured production costs before activation.

The original native scripts retain their command interfaces. Important
production ordering not encoded by Q1/MD alone:

- Run S1 before Q2 reductions that read its period-table schema; H9 must include
  `wf_v9_K5S_loo` for `rerun23_lead/legacy_gate.py D`.
- Run Q2 lead refits before `lead_ic2026/compute.py`, then lead-D controls and
  block sensitivity. Both spot-dominant and perpetual-dominant refits are needed.
- Run scale core before leg-data reductions; leg-data tables precede block and
  event-definition baseline IC checks. Scale table 3 also needs Q1, OLS groups,
  slopes_direct and role_lags.
- Spot-fall: run `compute.py pilot`, `compute.py full`, `diagnose_E.py`,
  `recover_E.py`, `supplement.py`, then `finalize.py`. Full computation defers E
  to the explicit recovery/finalization stages. `E_ols_corrected.csv` is produced
  by the finalizer using daily accumulation of float32 residual squares; its
  precision differs from the abandoned initial direct float32 sum.
- Event sensitivity: baseline primitive pilot, base dataset/fits/summary,
  baseline gates, all six datasets/fits/summaries, boundary check, then
  `finish.py`. Baseline IC checks read newly computed leg-data tables.
- Forward-fill: construct both rules' caches, fit both rules for all test months,
  evaluate parts and diagnostics, then `finish.py` to produce `gross_net_grid`.

Historical reconciliation scripts consume other newly calculated result tables,
not shipped tables. Ledger-dependent checks were replaced by those direct
sources or removed from numerical production; paper stage separately validates ledger
bindings after these producers finish.

## Schemas and deterministic controls

Prediction Parquet keys are `event_id` in their original canonical order, with
`day`, month and driver metadata. IDs and counts are exact. Legacy REF2 writers
preserve float32 target/prediction serialization and original column names.
Fitting uses original eligibility, preceding 12-month training windows,
3,600-second purge, preprocessing and feature lists.

`block_leg_metrics.csv` keys are `(statistic,sample,period,block_days)` and
contains numeric `value,lo,hi,n,observed_days,seed,reps`. Blocks are 1,3,7,14,30;
the draw engine uses original seed `20261202+10*h`, including seed 20261252 at
h=5, 9,999 repetitions, noncircular observed-day blocks and the original batch
order. Tree and OLS columns share draws. Ratio draws remain paired across legs.
The original displayed `SEED` and `reps` fields are retained.

Event primitives have explicit parameters: trigger/close thresholds, center
half-life and scale half-life. The original six variants and fixed two-sigma
formation band are preserved. Baseline primitive arrays and catalogue outputs
were compared over January 2020; alternative primitive comparisons used one day.

Scale diagnostics preserve pooled, within-month-demeaned and monthly-mean
estimands with paired original draws. Leg tables keep physical legs distinct
from driver-relative following/leading roles. The evaluator smoke covers real
January 2021 predictions, not fabricated result values.

## Validation and resources

Run `python replication/tests/robustness_stage_checks/test_static.py` for source and task-list checks.
Submit `tests/robustness_stage_checks/smoke.py`, `cell_smoke.py`, `refit_smoke.py` and
`refit_repeat.py` through Slurm; their explicit reference arguments are for
development comparison only and cannot emit production receipts.

Recorded evidence is in `tests/robustness_stage_checks/evidence.json`. Kernel parity: 129 checks;
evaluator parity: 311 checks; exact within-environment refit repeat: nine
mode/horizon files. Full one-window lead refit matches the retained reference.
Panel and horizon refits fail original absolute 1e-9 prediction comparisons,
with maxima about 1.19e-7 and 2.38e-7 respectively. No tolerances were widened.
IDs and actual outcomes match in those failed comparisons. This needs upstream
environment/BLAS calibration before declaring reference acceptance.

Measured smoke jobs used one CPU. Kernel test: 14 seconds, 912 MiB process peak;
evaluator cells: three seconds, 259 MiB process peak. Repeating lead/panel/horizon
fits took 48 seconds, about 2.6 GiB process peak. Request 1 CPU/4 GiB/10 minutes
for evaluator kernels and 1 CPU/8 GiB/10 minutes for one-window refits. These are
not estimates for whole MD attribution, neural/general refits, or all S2 stages.
No full 2020–2026 numerical rebuild was run. Retained development output disk
usage was 35,565,568 bytes; input links point to historical read-only sources and
are excluded from a blank-environment proof.

Known limits: complete Q1/MD task lists are source-inspected, not run end to end;
Q2/S1/S2 launcher integration is outstanding. Referee general/tree/MLP retraining,
all sensitivity fit variants, funding attribution and final full-table reductions
have not been run here. The locked environment, raw-derived predecessor chain,
import closure after integration and complete manifest-table acceptance remain
mandatory integration gates. Do not enable production receipts based only on
this smoke evidence.

## Follow-up: historical threads and generated-input readiness

The follow-up supersedes the resource advice above for historical fitting.
Private `regime_v9/{run,production}.sbatch` and `missing_v4/wf_array.sbatch`
explicitly use two BLAS/OpenMP/MKL threads; the retained January 2025 timing
records also say two CPUs. At those settings, job 3524826 restores exact horizon
parity. Panel still fails its retained-reference prediction checks. Running the
unmodified original panel source at two threads in job 3524942 also fails against
the saved output. The explicit feature builder, layer definitions and solver are
AST-identical to the original.

The panel bisect verifies identical training/test IDs, feature-column order and
values, target columns and Gram matrices when changing two versus three horizons
or full-only versus all layers. Coefficient differences from saved coefficients
are around 1e-10. Applying saved coefficients to the current test design restores
exact saved float32 predictions; C/F array layout does not remove the current
coefficient discrepancy. The immediate cause is coefficient drift crossing
float32 rounding boundaries; the ultimate source of that historical coefficient
drift is unverified. No tolerance was widened and panel reference acceptance
remains failed. Reusing saved coefficients is test-only, never a production fix.

Private REF1's runner prescribes two threads, REF2's runner four, and MD's
numerical runners one. `tasks.py` now declares and applies these stage-specific
thread settings and refuses insufficient CPU allocations. It also supplies a
proposed complete Q2 task list, including original pre-repair outputs, endpoint
repair, both refit variants and final reductions. Q2 receipt integration remains
unverified; the repair reducer intentionally updates the earlier h60 table cells.
January 2026 REF2 lead refits for both groups, panel and all five horizons match
retained prediction columns exactly with four threads (job 3524940).

The complete REF1 finalizer passes on explicit historical parts in job 3524938:
1,296 A rows, 480 internal checks, 106 table-column comparisons. REF2 A/B/C and
both E reductions pass after the original h60 repair stage (3524993 followed by
3525045); comparing pre-repair E to the final table correctly fails. These are
historical-input development reductions and do not establish generated-input
acceptance. General D reduction and final closeout subsequently pass in job 3525048, giving 78 numeric-column comparisons across all six principal result tables.

`preflight.py` performs a read-only presence/containment inventory for Q1, Q2 or
MD. `tests/robustness_stage_checks/run_pipeline_window.py` prepares a separate writable root using
only listed generated inputs, hashes them, then runs one Q1 or MD fit window with
per-command time/RSS logs. It refuses missing inputs and links outside the
supplied upstream root. Example readiness check (no numerical execution):

```sh
python replication/tests/robustness_stage_checks/run_pipeline_window.py --stage Q1 --month 2021-01 \
  --input-data GENERATED_DATA --run-root FRESH_RUN --preflight-only
```

Remove `--preflight-only` only inside a suitably allocated Slurm job, after
upstream data stage events/lags and model stage models/trading stage trading outputs are available. This
runner is implemented. A partial delivery of the data stage contains January–March 2020 event tables, with K5 lags and subsequent
ten months absent. The check found Q1 missing 26/29 and MD missing 27/30 required
files for January 2021, without escaped inputs. No historical data is substituted
when this readiness gate fails. Static tests cover missing/escaped-file rejection
and the expanded Q1/Q2/MD task graphs.

## Approved float32 prediction policy, version 1

The coordinator explicitly approved a prediction-serialization policy before
full comparison: float32 predictions from matched locked fits may differ by at
most one float32 ULP; coefficients/float64 analytics keep atol 1e-9 and rtol
1e-8, and downstream metric/table tolerances are unchanged. Changed printed
digits remain failures. `prediction_parity.py` implements exact ordered-bit ULP
distance rather than a blanket observed-range absolute floor. Actual outcomes
and IDs remain exact; nonfinite predictions fail. Reports count exact,
ULP-only, old absolute-only failures, and values exceeding one ULP separately.
The approved policy and local changelog are in
`tests/robustness_stage_checks/PREDICTION_POLICY.md`; shared frozen tolerance JSON and comparison
integration are paper stage-owned.

Versioned recheck reports preserve all original strict-failure files and the
unmodified original-source artifacts. Exact ULP inspection reveals that the
previous "one-ULP" description applies to the maximum absolute differences,
not every individual difference: two adapter panel columns have three/four ULP
differences near zero. They fail the literal one-ULP rule. Seventy-five historical
horizon columns remain exact; seven panel columns are ULP-only passes, twenty
are exact, one passes the unchanged analytic tolerance, and two fail. The full
unmodified-source panel also has larger ULP distances at small magnitudes.
These are reported without changing the approved bound. All 120 coefficient
and float64 metric column checks pass PLAN tolerances, and all 34 compared
monthly-panel display cells remain unchanged at their original six decimals.
Full manuscript printed-digit acceptance still belongs to paper stage's complete run.

### Policy v3 recheck after paper stage publication

paper stage pushed frozen policy_version 3 at
`386d8b9ef7a533e3ae0bac4d0842779667d5e685`. Its tolerance JSON SHA256 is
`f4ff62bf7101036347a5df53ce7df06f7f6cccafd948d551c271e7bd7daa616e`.
robustness stage now uses its named entry
`float32_locked_fit_predictions_reference_ulp_or_analytic_floor`: difference at
most one ULP at the reference magnitude OR at most 1e-9 absolute. Ordered-bit
distance is retained as a diagnostic; the reference-magnitude width determines
acceptance, matching paper stage at powers of two. Counts are exclusive for changed
values: a value within the absolute floor is a floor pass; otherwise an accepted
value is a ULP-only pass. Exact values belong to neither count.

Slurm job 3525124 passes after that paper stage push, with the commit and policy hash bound
in its report. Adapter panel: 31 `absolute_floor_prediction_passes`, 30
`ulp_only_prediction_passes`, no failed columns; three values require the floor.
Unmodified-source panel: 603 floor passes and 594 ULP-only passes, no failed
columns; all original artifacts remain untouched. All 75 adapter horizon columns
are exact. All 120 analytic comparisons and all 34 original six-decimal display
checks pass, with no changed printed digits. The four numerical policy edge
tests include 6e-11 passing, 2e-9 failing and the reference-exponent boundary.
The job used one CPU, took four seconds and sacct reports 240,876 KiB MaxRSS.
The policy decision, v1 findings and v3 refinement are retained in the local
changelog; sanitized v3 evidence is `tests/robustness_stage_checks/policy_v3_evidence.json`. No full
manuscript or blank-run acceptance is inferred from this retained-fit recheck.
