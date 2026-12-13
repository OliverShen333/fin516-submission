# Raw-data pipeline and source interfaces

Path A replays shipped numerical results. Path B computes from read-only raw
archives into an empty writable run.

The canonical full command, measured costs, storage and isolation procedure
are in [FULL_RUN.md](pipeline/FULL_RUN.md). Run from the repository root:

```bash
python replication/pipeline/run.py --raw-root "$RAW_ARCHIVES" --run-root "$NEW_RUN" --max-running 8 --max-array-tasks 8 --prune
```

`RAW_ARCHIVES` contains the `binance/` subtree. `NEW_RUN` must be new or empty.
Add `--dry-run` to inspect the graph without creating outputs or submitting jobs.
The launcher loads the documented module and bootstraps the offline, version-
checked CPU environment in Slurm before numerical tasks execute. It sets the
configured raw/data/results/work/paper roots; raw archives remain read-only.

[stages.json](pipeline/stages.json) records stage dependencies, output parents
and resources. [adapters.py](pipeline/adapters.py) expands the owners' command
lists, including disjoint model windows, selection/freeze/reduction phases and
bounded arrays. Catalogue construction remains one chronological writer.
No numerical adapter submits nested jobs. The later O-post node waits for MD,
S1 and C, avoiding a cycle with O predictions and their diagnostic consumers.

Each task receives its own atomic success receipt only after its commands and
declared outputs complete. Failures record their command/log/reason separately.
Receipts bind upstream receipt hashes, source/lock/configuration/environment
hashes and output hashes. Resume requires matching run-local evidence and
retains active submissions. Changed production source requires a fresh run.

| Package | Numerical interfaces, schema and resource evidence |
|---|---|
| launcher | [Launcher/environment contract](pipeline/launcher_environment.md) |
| data stage | [Raw prices, events, features, funding, fees and data summaries](pipeline/data_events_features.md) |
| historical stage | [Historical v3/v4, driver, regime and descriptions](pipeline/historical_descriptions.md) |
| model stage | [Selection, event models, final models and replacement statistics](pipeline/selection_event_models.md) |
| general-model stage | [General features, original H18, general23 and general MLP](pipeline/general_features_models.md) |
| trading stage | [Delay/net trading and ordinary 2026 reruns](pipeline/trading_oos.md) |
| robustness stage | [Referee, attribution, stability and sensitivity](pipeline/robustness_referee.md) |
| paper stage | [Ledger recomputation, assets and numerical comparison](pipeline/ledger_paper_comparison.md) |

The integrated [contract](pipeline/CONTRACTS.md) and executable registry take
precedence over historical per-script batch examples. `source_map.json` supplies
the compatibility import tree. New numerical code uses normal imported helpers
instead of executing extracted source strings.

The shared [protocol](pipeline/protocol.json) supplies method settings to stages
and ledger recomputation. [Literal classifications](pipeline/numeric_literal_classification.json)
cover all 289 inventoried manuscript lines; [claim checks](pipeline/claim_checks.py)
recompute assertions such as monthly positivity, funding-removal bounds and
rounded cutpoints. Definitions, dates, fee inputs and typography remain literal.
Manuscript source and displayed text are unchanged.

For the downstream integration smoke, add `--smoke --input-data GENERATED_DATA`.
This explicit input must be a generated 2020-01 through 2021-01 data tree. The
launcher hashes and links its files into a separate smoke root and builds the
February price padding needed by G. Receipts remain labeled smoke. A 13-month
root cannot supply 2025 training or 2026 forecasts, complete multiyear period
reductions, or the full ledger. These require the full run.

Historical code may expose optional provenance replay, but ordinary 2026 rerun
mode requires neither a private token nor a private git object. A rerun is a
third-party recomputation of a previously evaluated holdout, not new untouched
holdout evidence. No missing cache may be replaced by a delivered estimate.
