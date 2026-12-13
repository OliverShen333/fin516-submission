# data stage: raw archives, events and descriptive inputs


Run commands below from the public repository root, in the locked environment,
inside Slurm. Set `FIN516_RAW_ROOT` to the read-only directory containing
`binance/`, and `FIN516_DATA_DIR`, `FIN516_RESULTS_DIR`, `FIN516_WORK_DIR` to
separate writable locations in this run. `FIN516_DATA_DIR` contains `derived/`
and `manifests/`; it is never the historical data tree. Every job starts with
`module purge; module load anaconda3/2025.12` before enabling Bash `set -u`
(the module initializer reads PS1). Set `PYTHONDONTWRITEBYTECODE=1`,
`OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1` for these stages.

The default development range is 2020-01 through 2025-12, in chronological
order. Array indices below are zero-based unless stated otherwise. Only a
diagnostic smoke sets `FIN516_MONTHS=2020-01,2020-02,2020-03`; production leaves
this unset. A shortened range is not a full-catalogue acceptance run.

## F calendar barriers

The integrated launcher uses `pipeline/formation.py`. Formation workers emit
monthly anchor states. One chronological reducer applies them before the
period workers read formation records. A second reducer fixes the reference
statistics and funding joins. Continuous and event extractions then run by
month. The final task retains the complete lag publication transaction and
the ordered extension. A completed pre-split F can be retained on resume
after the usual source review.

## Launcher adapter registration

Register `code/01_data/run_stage.py` for R, D, DA, funding, E_features,
E_catalogue, E_outcomes, F, FE and DS. Pass `--stage STAGE` or export
`FIN516_TASK_JSON` with `stage`, the complete selected `months` list, optional
`month`/`market`, and `smoke`. `FIN516_TASK_ID` selects a zero-based month task;
DA uses spot months followed by perpetual months. Command vectors are
`[PYTHON, "replication/code/01_data/run_stage.py", "--stage", STAGE,
"--months", ...MONTHS]`, plus `--smoke` for diagnostic tasks. This adapter
does not submit jobs and requires a Slurm allocation. F computes formation,
period, funding joins, continuous features, signal data, lags_v3, K5/K1 and
lag QC. K5/K1 are built in a new transaction directory before complete files
are published, so an interrupted F can be rerun without trusting partial lags.

Required graph corrections: R is **singleton**, not one manifest writer per
month; DA's real path is `data:derived/full_trade_audit_v1`, not directly under
data. Catalogue output is plural `data:derived/stage2_rms_full_v1/catalogues`,
with `catalogue_summary.json` in that same stage directory. These are files,
not directories to mkdir. `data:manifests/raw_inventory.json` now accompanies
the two compatibility manifests. Its schema is version/raw_root/logical_inputs/
files/checksums_verified, and files contain the receipt rows. E_catalogue runs
the historical singleton followed by the 2026 replay for the full range;
development outcomes explicitly exclude later 2026 closure files. The full
extension adapter currently requires all 83 months; real 2026 partial-range
integration is not asserted. G is general-model stage's builder, consuming data stage prices and events.

The catalogue also publishes `results:catalogue_summary.json` for paper stage. It has
integer `raw_events`, `raw_events_by_year`, event_counts by half and a
cross_check object. Counts come from unique catalogue IDs and must equal
opened counts. After H4, `python replication/code/01_data/catalogue_summary.py`
checks `sample_funnel.csv` separately for every horizon: one all_events cell
per year, with no summation across horizons. The result is written to
`results/catalogue_funnel_check.json` (a full copy of the summary with the funnel
status `passed`). Stage E_catalogue is the only writer of `catalogue_summary.json`;
DS never rewrites it, so the recorded E_catalogue receipt stays valid. DS calls that check first, so the launcher
must add **H4** to DS dependencies. Until that downstream table exists, the
summary explicitly records `pending_downstream`, not a successful funnel check.

launcher's raw root spelling `FIN516_RAW_DIR` is accepted as well as RAW_ROOT.
Production code resolves result inputs directly through RESULTS_DIR. New
legacy source-map entries needed: `ext2026_stage.py` and
`ext2026_formation_aggregate.py`. Both are in `code/02_events/legacy`.

## Inputs and schemas

* Trade ZIPs: a CSV member with columns aggregate ID, price, quantity, first
  execution ID, last execution ID, exchange timestamp, buyer-is-maker; spot
  has microsecond timestamps from 2025-01, other inputs use milliseconds.
  Prices must be positive and finite. Exact duplicate records are excluded
  after validating every field. The 2026 constructor also excludes verified
  replay blocks. Raw-record totals include these excluded records.
* Funding ZIPs: `calc_time` (actual UTC milliseconds),
  `funding_interval_hours`, `last_funding_rate`. Preserve actual timestamps;
  validate one observation per nominal eight-hour slot.
* Price protocol: `code/01_data/inputs/price_protocol_v1.json`.
* Fee protocol/evidence: `inputs/fee_specification_v1.json` and
  `inputs/fee_evidence_v1/*.txt`, relative to `code/01_data`. These are
  versioned exchange evidence and scenario assumptions, not trade-derived
  estimates. Unknown historical intervals remain UNKNOWN. No network is used.
  Nine nonempty archival text extracts are included; other registered sources
  retain their official URLs and short documentary quotes. Empty historical
  extraction placeholders are not shipped as evidence.

The requested 249 market-month inputs are **logical** inputs. The actual
archive tree used for testing contains 278 physical ZIPs: November 2026 spot
uses all 30 daily ZIPs instead of one monthly ZIP. The manifest builder
prefers monthly inputs and requires every calendar day before using daily
fallback. `inputs/raw_receipts_2026.json` records 62 physical 2026 files and
their actual SHA256/bytes, representing 33 logical market-month inputs. Those
receipts record the SHA256 of each file, which equals the exchange CHECKSUM.
Production recomputes hashes and compares recorded receipts plus any adjacent
exchange CHECKSUM files.

## Development commands and graph

Let `L=replication/code/02_events/legacy` and
`D=replication/code/01_data`. Expand these shell variables in each job.

| Stage | Command | Depends on | Outputs, relative to DATA_DIR |
|---|---|---|---|
| Inventory | `python "$D/raw_inputs.py" --through 2026-11` | raw ZIPs | `manifests/all.json`, `manifests/through_2026-11.json`; list of dataset/date/path/size/SHA256/status |
| Daily counts | `python "$D/archive_daily.py" YYYY-MM` | inventory | `derived/full_trade_audit_v1/<market>_<month>_daily.csv`; `date,agg_records` (raw counts) |
| Prices | `python "$D/legacy/all_month_prices.py" YYYY-MM` | inventory | `derived/all_months_v1/prices/<month>/{spot,perp}.parquet`, manifest.json |
| RMS features | `python "$L/stage2_rms_full.py" features` (array 0-71) | current and preceding month's prices | `derived/stage2_rms_full_v1/features/<month>.parquet`, validation JSON |
| Catalogue | `python "$L/stage2_rms_full.py" catalogue` (**one serial task, no array**) | all 72 features | `catalogues/rms{2,3}/<origin-month>/<closure-month>.parquet`, monthly state, validation, catalogue_summary.json |
| Outcomes | `python "$L/stage2_rms_full.py" outcomes` (0-71) | singleton catalogue, current/next features | `outcomes/<month>/events_rms{2,3}.parquet`, survival, all 12 horizons, daily sums |
| Formation monthly | `python "$L/stage3_formation.py" monthly` (0-71) | outcomes, current features | `derived/stage3_formation_v1/<month>_rms{2,3}.parquet`, state JSON |
| Formation aggregate | `python "$L/stage3_formation.py" aggregate` (singleton) | all formation monthly | `formation_rms{2,3}.parquet`; carries anchor state and computes driver/reentry/reversal flags |
| Period monthly | `python "$L/stage3_period.py" monthly` (0-71) | formation aggregate, prices, outcomes | `derived/stage3_period_v1/<month>_rms{2,3}.parquet`, activity/eligibility CSV |
| Period aggregate | `python "$L/stage3_period.py" aggregate` | all period monthly | `events_rms{2,3}.parquet`, activity/profile/cell tables in derived and `eda/events/stage2_rms_full/period` |
| Event reference | `python "$L/stage3_event_features.py" prepare` | period aggregate | `derived/stage3_event_features_v1/feature_reference.json`; computes five-bin D/z boundaries directly, no old scale_z file |
| Funding joins | `python "$L/stage3_funding.py" prepare` | inventory, event reference, formation/period aggregate | `derived/stage3_funding_v1/{funding,events_rms2,events_rms3}.parquet`; guarded backward settlement join |
| Continuous monthly | `python "$L/stage3_continuous.py" monthly` (0-71) | formation aggregate, all intervening price months | `derived/stage3_continuous_v1/formation/<month>_rms{2,3}.parquet` |
| Continuous aggregate | `python "$L/stage3_continuous.py" prepare` | funding joins, continuous monthly | `formation_rms{2,3}.parquet`, reference.json |
| Event lags | `python "$L/stage3_event_regression.py" extract` (0-71) | formation, current/previous/next features | `derived/stage3_event_regression_v1/events/<month>/rms{2,3}_h{1,5,10,30,60}.parquet` |
| Signal | `python "$L/signal_dataset_build.py"` | formation, continuous aggregate, funding joins, event lags | `derived/signal_dataset_v1/{dev,lockbox_2025}/<month>.parquet`, manifest |
| Original lags | `python "$L/signal_lags_build.py" INDEX` (0-71) | signal, current/previous/next features | `derived/signal_dataset_v1/lags_v3/<month>.parquet`; preserves missing-history rows |

The catalogue carries its active/armed state across the entire selected range.
Feature construction reads 3,600 generated seconds from the preceding month;
it never uses a private EMA checkpoint. Final open events receive an explicit
administrative end code. `catalogue_summary.json` counts opened events for
each RMS half-life; the full RMS2 acceptance count is 1,908,426, checked by
the independent acceptance stage rather than used to generate rows.

Price schema (one row per calendar second): integer `grid_us`, `last_us`,
`buy_us`, `sell_us`, `agg_count`, `switch_count`, `last_sign`; floating `last`,
`buy`, `sell`, `balanced`, `median1`, `median5`, `vwap1`, `vwap5`, `quantity`,
`buy_quantity`. No own-second VWAP is filled. RMS schema: integer `clock`,
floating `spot,perp,basis,mu,sigma2,sigma3`, boolean
`eligible2,eligible3,reset`. `clock*1000000-1 == grid_us`.

Event IDs are `rms<half>_<start-second>`. Catalogue rows contain start/end,
frozen center/scale/basis/sign/prices, first gap, end code, overshoot flags,
origin month/day and duration. Outcomes retain event ID, horizon, availability,
continuous-path flag, initial deviation and the signed/normalized repair
components. Formation rows retain all events with backward anchor fields,
push decomposition, missingness and driver flags. Signal and lag column lists
are defined in `signal_dataset_build.py` and `signal_lags_build.py`, and the
signal manifest records the generated schema. Joins validate unique event IDs.

## 2026 extension

Preserve the development outputs above before extending. For each 2026 month,
run `python "$D/legacy/ext2026_prices.py" YYYY-MM` after inventory. Then:

1. `python "$L/ext2026_stage.py" features`, array **1-11**.
2. `python "$L/ext2026_catalogue.py"`, one serial task. This reconstructs
   state from this run's 72 development feature months, checks this run's
   monthly counts, and writes only 2026 closures.
3. `python "$L/ext2026_stage.py" outcomes`, array 1-11; then
   `python "$L/ext2026_stage.py" formation`, array 1-11.
4. `python "$L/ext2026_formation_aggregate.py"`, singleton. Carries anchors
   from generated development state and writes `stage3_formation_v1/ext2026`.
5. `python "$L/ext2026_stage.py" period`, `continuous`, and `extract`, each
   array 1-11 after the formation reducer.
6. `python "$L/ext2026_funding.py"` after development funding joins and 2026
   formation; then `python "$L/ext2026_signal_build.py"` after all monthly
   period/continuous/extract tasks. Outputs live in `signal_dataset_v1/ext2026`
   and `signal_dataset_v1/lockbox_2026`.

Do not rerun development outcomes after the extension: the development
administrative endpoint and the real later closure intentionally coexist in
catalogue storage, while the extension formation reducer patches the carried
event's end for its new sample. K5/K1 causal lag builders belong to historical stage/general-model stage.

## Descriptive/fee commands

* `python "$D/funding_settlements.py"`: raw inventory to all 7,578 settlements,
  independently of events/models; writes development funding and
  `signal_dataset_v1/ext2026/funding_ext2026.parquet`.
* `python "$D/p81_funding_stats.py"`: raw funding plus the newly generated
  settlement cross-check to `RESULTS_DIR/2026-12-06_data_summary/funding_stats.csv`
  and funding_stats_check.json. Equal settlement weights, bp = rate*10000,
  linear q10/median/q90; four rows P1/P2/P3/2026.
* `python "$D/fee_inputs.py"`: versioned fee specification/evidence to
  `RESULTS_DIR/2026-12-04_binance_fees/{tables,evidence}`. Produces the complete
  fee schedule (185 rows), LP program table (45), zero-fee windows (4),
  scenario_values (56), source registry and evidence hashes. It refuses to
  overwrite existing fee deliverables; use a fresh stage output on retries.
* `python "$D/overview_from_raw.py"`: generated feature and development
  formation files to `2026-12-01_research_overview/data/{F01_coverage,
  F06_monthly_driver,fee_windows}.csv` plus provenance. Coverage counts calendar
  and paired VWAP seconds. Fee windows use 30 full days on each side, exclude
  the event day and assign event time as start-1.
* `python "$D/oos_descriptive.py"`: optional standalone numerical utility, **after O descriptive evaluation and
  references**, reads only newly generated `2026-12-06_oos2026_desc/reference_v2`
  and `tables/oos2026` and produces all comparison CSVs and
  `tables/range_comparisons.csv`. Range labels are below/above/within range. No HTML/report
  toolkit or historical accepted.json is a numerical prerequisite. trading stage also ports
  this numerical producer into O; the integrated DS adapter therefore does
  not invoke this utility or rewrite O-owned comparison CSVs.
* Run `python "$D/data_summary/compute.py"`, then `compute_2026.py`, then
  `compute_dataset.py` after historical stage H9 predictions, K5 lags, trading stage prepared outputs and
  descriptive tables exist. Their previous-summary reads are **this run's**
  outputs; no ledger, shipped measured table or old EDA is read. Outputs are
  the data-summary CSV family under `2026-12-06_data_summary`. Dataset counts
  use freshly generated daily raw counts and price manifests. The 83-month
  aggregate has not been exercised by this package's bounded smoke.

paper stage must route generated funding_stats.csv to the generated ledger/paper input;
the production script does not write beside its source or into shipped paper.

## Smoke, acceptance and resource requests for the launcher

Numerical smoke commands, inside Slurm:

```
python replication/code/01_data/raw_inputs.py --through 2020-03
# Daily counts and all_month_prices for 2020-01, 2020-02, 2020-03.
export FIN516_MONTHS=2020-01,2020-02,2020-03
python replication/tests/data_stage_checks/smoke_stages.py
python replication/tests/data_stage_checks/test_boundaries.py -v
python replication/tests/data_stage_checks/compare_reference.py --data-root "$FIN516_DATA_DIR" --reference-root REFERENCE --months 2020-01 2020-02 --out COMPARISON.json
```

The comparator alone may read explicit reference roots. It checks every
nonfloating field exactly and floats with atol=1e-9/rtol=1e-8 while reporting
whether they are actually exact. The observed January-February comparisons
were exact for every tested float. Daily dates normalize to UTC before exact
comparison. Funding comparison uses atol=1e-12 and exact n/days/periods;
fee CSVs use exact string equality. Generated fixtures test the timestamp-unit
change, cross-chunk duplicates, 2026 replay exclusion and state split at an
active event. No test initializes from a historical checkpoint.

Use `ntasks=1, cpus-per-task=1` throughout data stage. Initial requests: raw inventory
and receipts 1 GiB/30min; daily count 1 GiB/30min; prices 8 GiB/60min per
month; features/outcomes/formation monthly/period monthly/continuous monthly/
event extraction/lags 8 GiB/30min per month; catalogue 8 GiB/30min singleton;
full event reducers/reference/signal 16 GiB/60min singleton; funding/fees
2 GiB/10min; overview 8 GiB/30min; full data summary **64 GiB/2h** pending
measurement because it retains pooled second arrays. These are requests,
not proven upper bounds for dense late months. Prefix every command with
`/usr/bin/time -v` and retain sacct accounting and per-stage byte counts.
For the combined F adapter, request **32 GiB/2h** after the 13-month pilot:
its batch accounting peak was 9.75 GiB, although the largest individual
process peak was 1.64 GiB. Keep both measurements in the evidence package.

Measured 2020-01/02/03 (one CPU): daily count 13.28/14.86/28.07s;
paired-market prices 50.50/55.60/104.40s; features 5.69/4.82/4.77s;
three-month catalogue 4.62s; outcomes 3.01/3.06/2.66s; monthly formation
1.71/1.68/1.66s; period monthly 16.36/15.49/16.26s; continuous monthly
2.21/2.12/2.17s; event extraction 3.16/3.36/3.42s; lags 1.33/1.51/1.36s.
Formation reducer 1.91s, period reducer 9.66s, feature reference 1.55s,
funding joins 2.95s, continuous reducer 1.68s, signal 1.97s.
All 83 funding months: settlements 1.35s, summaries 1.12s.
All 2026 receipts: 23.21s. Fee build about 0.13s. Partial overview 1.32s.
Per-process peaks: prices 1.35 GiB, features 1.03 GiB, period 1.19 GiB,
catalogue 1.02 GiB; comparator 1.89 GiB. Slurm job peaks are higher (up to
4.00 GiB), so use the requests above until full-window calibration.

Linear extrapolation over 83 months is only a lower-confidence planning
estimate: daily counts 26min; prices 97min; features 7min; catalogue 2min;
outcomes 4min; formation monthly 2.4min; period monthly 22min; continuous
monthly 3min; extraction 4.6min; lags 2min. Reducers must also scale with event
counts; late data are denser than these months, and no full-run upper bound
is established. Three-month data occupy 1.754 GB, a linear 83-month estimate
of 48.5 GB before downstream model caches. No full 2020-2026 rebuild was run.

A raw-byte extrapolation is more conservative for the trade scans: the three
measured months contain 1,343,123,288 compressed trade bytes, while the full
local inventory contains 102,482,005,657. Scaling measured scan time by that
ratio gives **71.5 CPU minutes for daily counts and 4.46 CPU hours for prices**.
This assumes comparable compression, trade distributions, disk and CPU, and
is still an estimate, not an elapsed-time guarantee. launcher should use this scan
estimate rather than the shorter month-only estimate when budgeting.

The subsequent 13-month prefix (2020-01 through 2021-01) completed with
348,685 RMS2 events, including 320,972 in 2020, and 248,505 RMS3 events.
All event/signal/lags_v3/K5/K1 IDs and QC passed. January, February and
December 2020 passed 63 complete file comparisons, every tested float exact,
with exact integer event fields. The 13-month data tree is 8.681 GB; a flat
83-month size extrapolation is about **55.4 GB before model caches**.
Observed data stage run-root peak was 9.248 GB, sampled every five seconds.

Across 13 months and 8,633,824,951 compressed trade bytes, prices used
1,345.75 wall seconds / 1,338.44 CPU seconds, peak process RSS 1,423,756 KiB;
daily counts used 367.24 wall / 362.20 CPU seconds, peak 193,288 KiB.
Scaling CPU time by full local compressed bytes gives about 4.41 CPU hours
for prices and 71.7 CPU minutes for daily counts. The remaining prefix costs
were features 65.99s, catalogue with unique-ID validation 15.16s, outcomes
41.99s, formation monthly 23.15s/reducer 5.87s, period monthly
211.50s/reducer 35.13s, event reference 1.69s, funding joins 7.79s,
continuous monthly 28.66s/reducer 2.50s, extraction 48.60s, signal 7.56s,
lags_v3 19.49s, K5/K1 with QC 26.91s. These measured prefix costs replace
guesses for budgeting; they do not certify the unrun full-range stages.

Known limits: full data summary and 2026 extension orchestration remain
integration tests. CSV/Parquet/JSON outputs use same-filesystem atomic
replacement; the fee builder uses exclusive atomic publication. launcher must still
reject missing/failed stage receipts rather than trust a partially completed
multi-file stage. acceptance run must provide enforced filesystem
isolation and final full-range acceptance. Tests here used the module
environment, not a fresh launcher lock bootstrap, and are not the blank-run proof.
