# Full raw-data run report

This report records one complete execution of the pipeline from the raw Binance archives on a Slurm cluster, and the comparison of its output with the results delivered in `replication/stored_results`. Every figure below was measured from the run's receipts, comparison files and isolation traces. Section 8 gives the commands that reproduce the figures.

## 1. Run provenance

| Item | Value |
|---|---|
| Final release commit of the run | `d011f100379552f77be374c74de07f57703cf874` |
| Execution | Slurm cluster, 8 simultaneous tasks per array, arrays of up to 32 tasks |
| Isolation | Production jobs ran in a sandbox that hides the delivered results (section 5) |

The run was resumed across successive release commits of the same source tree, and the launcher recorded each source change in `work/source_change_log.json`.

The repository tree differs from the executed release in documentation, launcher and environment handling, the paper and ledger files, and 25 files under `replication/code`. Those 25 files differ in message and comment wording, the raw-input registration check, and the comparison classification and tolerance explanation files. The numeric thresholds of the comparison tolerances are identical in both trees. The repository tree itself was checked with the stored-results rebuild (section 7), not with a second raw-data run.

## 2. Raw archives

All 278 archives of `raw_data_manifest.csv` were verified by size and SHA256 against the manifest: 278 of 278, 102,482,079,490 bytes (95.44 GiB).

## 3. Tasks

| Item | Count |
|---|---:|
| Stages | 39 |
| Planned tasks | 3,193 |
| Tasks with a receipt (38 stages) | 3,192 |
| Receipts with status `succeeded` | 3,192 |
| Failed receipts in the final state | 0 |

The 3,193rd task is the `comparison` stage. It ran once to completion in 242 seconds and wrote its outputs. Its exit status is 1, because the comparison command exits with 1 whenever a compared cell differs from its delivered value by more than the tolerance of its class (section 6 lists every differing cell). The stage therefore has a failure record and no receipt.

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

Production jobs and the launcher ran under `bubblewrap` with the network, IPC, PID and UTS namespaces unshared and the root file system read-only. Inside the sandbox the release tree, the raw archive directory, the wheelhouse and the system runtime are read-only, and only the run directory is writable. The sandbox hides the delivered results: `replication/stored_results`, `replication/paper/{ledger,tables,figures}`, `paper/build`, `ledger_ci_macros.tex`, `ledger_numeric_reference.json`, `numeric_reconciliation.json` and `docs/replication_comparison.json` are empty or unreadable for every stage except `comparison`. The private research repository and all other directories are absent.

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

The SHA256 of the shipped `paper/build/main.pdf` is `f686fe83e2743c59a5ae737dfb8f0f5479ccb30d6ae3e2a04bbf6776caf975ca`. PDF metadata differs between builds, so `docs/replication_comparison.json` records the shipped hash (`shipped_pdf_sha256`) next to the hashes of the two fresh compilations (`reference_sha256` and `rebuilt_sha256`).

Ledger comparison from the raw-data run, per key (the ledger does not depend on the manuscript layout):

| Item | Count |
|---|---:|
| Delivered ledger keys | 1,685 |
| Of these present in the rebuilt ledger | 1,685 |
| Values exactly equal | 1,580 |
| Values equal to a relative 1e-12 | 42 |
| Values equal to an absolute 1e-9 plus a relative 1e-8 | 23 |
| Values equal as text | 40 |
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
| Receipts, tasks, elapsed times and requested CPUs | `work/receipts/*.json`, `work/submission.json` |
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
