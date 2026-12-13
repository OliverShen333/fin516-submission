# Leadership and Predictable Repair in Bitcoin Spot-Perpetual Basis Deviations: replication package

## Run everything

One command takes a fresh clone on a Slurm cluster to the finished paper PDF:

```bash
bash replication/run_all.sh --workdir /path/to/large/disk/fin516 --detach
```

Prepare the login and compute nodes using the [requirements](#requirements) below.

The command runs these steps in order and writes everything below the work directory (put it on a large disk, for example your scratch space):

1. Preflight: Slurm commands, Python version, network, free space and quota.
2. Environment: the pinned Python dependencies in a shared virtual environment (`venv/`).
3. Data: the 278 archives of `raw_data_manifest.csv`, 95.4 GiB, downloaded with 8 connections and checked for size and SHA256 (`raw/`).
4. Pipeline: a read-only copy of this checkout (`release/`), then the launcher submits every stage to Slurm (`run/`).
5. Paper: the last stages build the PDF. The command prints its location together with the ledger, the result tables and the comparison summary, and copies the PDF to `output/main.pdf`.

Resume and status: run the same command again. Finished files and stages are verified and skipped. `bash replication/run_all.sh --workdir /path/to/large/disk/fin516 --status` prints the finished stages, the running jobs and any failed tasks. With `--detach` the monitor runs in the background under the login node’s process policy and writes `logs/run_all.log`. Published PDFs are verified and copied atomically after comparison. Keep the run directory and its logs when investigating a failed retry.

Only the data: `bash replication/run_all.sh --workdir /path/to/large/disk/fin516 --from-stage data --download-only`. Use `--dry-run` to see the detailed Slurm plan from an empty work directory. Use `--to-stage preflight` to run only the checks. Scheduler partition, QOS, account, job limits and the module are set in one file, [config.example.env](config.example.env): copy it to `<workdir>/config.env`. The launcher option `--prune` is off by default; `--prune` after the final comparison deletes receipt-verified generated data, and such a run cannot be resumed.

## Run without Slurm

```bash
bash replication/run_all.sh --workdir /path/to/large/disk/fin516 --local
```

The local scheduler runs jobs and arrays from the same launcher on one Linux machine, with the same dependency graph, package pins and task receipts. It schedules processes within the CPU and memory requests and keeps its queue and accounting under the run root. It uses fixed array throttles and skips the optional Slurm rebalancer.

Allow about 270 GiB of free disk and install Python 3.13 and the [paper tools](ENVIRONMENT.md). The run requires roughly 1,063 CPU hours and up to 64 GiB of RAM for one task. Provide at least 64 GiB of RAM and allow for the operating system. Ideally the scheduler has at least 64 GiB available after that allowance. Wall time is approximately CPU hours divided by cores when the graph can keep them busy. For example, allow about 35 hours on 32 cores plus time for serial stages and downloads. A different CPU count or BLAS library can change floating-point roundoff.

The default scheduler budget is all available CPUs and 90% of physical RAM. Use `--local-cpus N --local-mem-gib N` or set `FIN516_LOCAL_CPUS` and `FIN516_LOCAL_MEM_GIB` to choose budgets. Use `--local --detach` to leave the run in the background, `--local --status` to see queued, running and completed tasks, and `--local --stop` to stop the scheduler and its running jobs. Repeat the original run command to continue with the completed receipts.

## What the project asks and finds

The paper asks who opens large Bitcoin spot-perpetual basis gaps and whether their repair can be forecast profitably.
It identifies 1,908,426 Binance events in 2020-2025; 2020 supplies initial training data.
The perpetual leads 55.8%, 8.3% and 85.1% of events before, during and after the zero spot-fee window.
The follower supplies most repair, while the leader generally continues away from repair after March 2023.
Five-second tree ICs in bp are 0.416 for spot and 0.330 for perpetual; held-out January-November 2026 values are 0.426 and 0.350.
The median initial deviation is 1.05 bp, against dated round-trip taker costs of 3.4-28 bp.
No tested one- or two-second-delay specification with at least 1,000 events has a positive net mean in either sample.
The [claim map](CLAIMS.md) supplies the ledger ids, paper locations and computational sources for these statements.

## Package map

| Location | Purpose |
|---|---|
| [MANIFEST.csv](MANIFEST.csv) | 41 table objects, 11 figures and 103 active in-text number families |
| [CLAIMS.md](CLAIMS.md) | Fifteen abstract/conclusion claims and supporting evidence |
| `paper/` | Manuscript source, frozen artifacts and ledger rows |
| `stored_results/` | Numerical inputs and text metadata |
| `code/01_data` through `code/06_paper_assets` | Selected computation sources grouped by stage; each stage has a README |
| [source_map.json](source_map.json) | Repository source to package mapping |
| [run_all.sh](run_all.sh), [run_all.py](run_all.py), [download_raw.py](download_raw.py) | One command from a fresh clone to the paper PDF; raw-data downloader with size and SHA256 checks |
| [config.example.env](config.example.env), [config.py](config.py) | One configuration for data, results, Python and disposable build locations |
| [PIPELINE.md](PIPELINE.md), [slurm](slurm/README.md) | Raw-stage commands and recorded allocation requests |
| [NOT_INCLUDED.md](NOT_INCLUDED.md), [STORED_RESULTS_NOTES.md](STORED_RESULTS_NOTES.md) | Scope decisions and stored-result and source-copy inventory |
| [acceptance/](acceptance/README.md) | Sandbox and tracing tools for the isolated raw-to-paper run |
| [check_package.py](check_package.py) | Wording, paths, manifest, source and exact numeric-string checks |
| [generate_manifest.py](generate_manifest.py), [reconcile_originals.py](reconcile_originals.py) | Repeatable current-source inventory and optional source-to-package numeric audit |

## Requirements

Use a Slurm cluster with outbound internet access on the login node and shared storage on all nodes. The launcher installs [requirements.txt](requirements.txt) with Python 3.13 in a shared venv. The first environment job checks Python imports and the compute node's TeX Live, pdfLaTeX, BibTeX, Latin Modern fonts and Ghostscript. See [ENVIRONMENT.md](ENVIRONMENT.md).

## Data availability / how to obtain data

Public sources are Binance BTCUSDT aggregate trades for spot and USD-M perpetual futures, and USD-M funding rates, January 2020 through November 2026 inclusive (83 months). Forecast evaluation uses 2021-2025 and January-November 2026. Public archive URL patterns are:

```text
https://data.binance.vision/data/spot/monthly/aggTrades/BTCUSDT/BTCUSDT-aggTrades-YYYY-MM.zip
https://data.binance.vision/data/futures/um/monthly/aggTrades/BTCUSDT/BTCUSDT-aggTrades-YYYY-MM.zip
https://data.binance.vision/data/futures/um/monthly/fundingRate/BTCUSDT/BTCUSDT-fundingRate-YYYY-MM.zip
```

Each archive has a neighboring `.CHECKSUM` file containing its SHA256. [Binance's public-data documentation](https://github.com/binance/binance-public-data) describes the schema, checksum convention and the change of spot timestamps to microseconds from January 2025. Preserve archive bytes, checksums and receipts: Binance may revise historical files. The price constructors handle timestamp units and exact duplicate records; 2026 uses the adapted constructor. The January 2020 through November 2026 archive inventory contains 95.4 GiB of compressed data. Historical derived caches occupied about 14 GB for RMS2, 85 GB for event/prediction caches and 8.8 GB for general features. Allow several hundred GB plus temporary decode space; these are planning estimates.

`fetch_manifest.py` enumerates the 278 archive URLs (249 monthly inputs, with November 2026 spot as 30 daily files) and records each server-reported byte count and the exchange SHA256 from the neighboring `.CHECKSUM` file. [`download_raw.py`](download_raw.py) verifies the frozen size and SHA256 before making each archive available. Commands are in [Obtaining the raw data](#obtaining-the-raw-data). The provided [CSV manifest](raw_data_manifest.csv) and [JSON manifest](raw_data_manifest.json) list every archive with its size and SHA256. Raw ZIPs and large derived caches are excluded from git.

The integrated manifest records 278 physical ZIPs for 249 logical month/market
inputs: November 2026 spot uses 30 daily archives in place of its monthly ZIP.
Stage R rehashes the actual files and records the input inventory of the run without downloads.

## Obtaining the raw data

The 278 archives (about 95.4 GiB) are listed in `raw_data_manifest.json` (same rows as the CSV). From the repository root, on a host with network access:

```bash
export FIN516_RAW_DIR=/path/with/about/100GiB/free
python3 replication/download_raw.py --raw-root "$FIN516_RAW_DIR" --workers 8
```

The downloader keeps partial ZIPs in `.part` files and resumes with HTTP ranges. An existing final file must match the published byte count and SHA256. Move any mismatching final file away before retrying. The monthly November 2026 spot archive falls outside the frozen input inventory.

The pipeline reads only these 278 archives. After downloading, point the launcher at the same directory (`--raw-root`, which contains `binance/`); stage R recomputes every size and SHA256 and compares them with `raw_data_manifest.json`.

## Run the pipeline step by step

### 1. Raw archives

Place the archives under one read-only directory `RAW_ARCHIVES` (see [Obtaining the raw data](#obtaining-the-raw-data)) so that each file sits at the `path` given in [raw_data_manifest.csv](raw_data_manifest.csv), for example `RAW_ARCHIVES/binance/spot/monthly/aggTrades/BTCUSDT/BTCUSDT-aggTrades-2020-01.zip`. The `url` column gives the public download address and the `sha256` column the expected hash. Other files in the directory are ignored.

### 2. Launch

From an immutable (read-only) checkout of this repository, with a shared venv prepared using `python3 -m venv` and `pip install -r replication/requirements.txt`, and `NEW_RUN` a new or empty directory on scratch storage:

```bash
/path/to/shared/venv/bin/python replication/pipeline/run.py --raw-root "$RAW_ARCHIVES" --run-root "$NEW_RUN" \
    --max-running 8 --max-array-tasks 8 --prune
```

Add `--dry-run` first to print the task graph without creating outputs or submitting jobs. Add `--partition`, `--qos` or `--account` if your site needs them; otherwise Slurm defaults apply. The launcher submits Slurm arrays and the paper build, loads `anaconda3/2025.12` inside each allocation, writes receipts for every task and does not run numerical work on the login node. Resume an interrupted run with `--resume`. `--prune` deletes receipt-verified generated data after the final comparison; omit it to keep the data. `replication/run_reproduction.sh` is a wrapper for the same command. The full option list, stage order and receipt rules are in [pipeline/FULL_RUN.md](pipeline/FULL_RUN.md).

### 3. Outputs

Everything is written below `NEW_RUN`:

| Path | Content |
|---|---|
| `results/` | result tables of every stage |
| `render/paper/` | rebuilt ledger, number macros, 22 table files, 11 figures and `build/main.pdf` |
| `work/receipts/` | one receipt per task (inputs, source hashes, output hashes) |
| `work/comparison/` | comparison with the stored results: `report.txt`, `comparison.json`, `cells.csv.gz`, `paper_precision.txt` |
| `work/pdf_comparison/` | page-by-page comparison of the rebuilt PDF with the delivered PDF |
| `work/logs/`, `work/failures/` | task logs and failure reports |

### 4. Comparison with the stored reference results

The last stage of the launcher (`comparison`) compares the new results with `replication/stored_results`, the rebuilt paper with the delivered one, and writes the output to `work/comparison/` and `work/pdf_comparison/`. The comparison is the only stage that reads the stored reference results. To repeat it on a finished run:

```bash
python replication/compare_results.py --reference replication/stored_results --new "$NEW_RUN/results" \
    --out comparison_out --reference-inventory
python replication/code/06_paper_assets/summarize_comparison.py comparison_out/cells.csv.gz
```

`cells.csv.gz` has one row per compared cell (status, source file, key, column, reference value, new value, difference and the tolerance class applied). `report.txt` and `comparison.json` summarise the counts per class; `paper_precision.txt` compares the printed paper (number macros, table files, figures and PDF pages). `summarize_comparison.py` counts numeric cells and the cells outside a band you choose (`--atol`, `--rtol`). The tolerance classes are described in [code/06_paper_assets/TOLERANCE_POLICY.md](code/06_paper_assets/TOLERANCE_POLICY.md). `--help` of each script lists its options.

### 5. Resources

The default plan has 39 stages, 276 submissions and 3,532 tasks. Arrays have up to 32 elements and throttle at up to 8 concurrent tasks per array. Individual task requests reach 64 GiB of memory (DS), 8 CPUs (H18) and 12 hours (T and O); F, GM and H18 request 32 GiB, and C, H13, H16, H4, H8, H9, O and replacement request 24 GiB. The launcher targets 32 simultaneous tasks and 80 CPUs. Each ready array has a minimum throttle of one, so an especially wide graph can exceed the targets. Slurm enforces the site limits. Budget about 170 GiB for the run directory and 95.4 GiB for the raw archives, so provide about 270 GiB of free space in total (the preflight defaults check 170 GiB for the run and 96 GiB for the raw archives). The reference configuration used 1,063 allocated CPU hours over 3,192 tasks and took about 20 to 30 hours of computation plus queue and transfer time.

Slurm must support job arrays and per-array throttles, `afterok` dependencies, `--kill-on-invalid-dep=yes`, `sbatch --parsable`, `squeue` and `sacct` accounting for array tasks. The optional background rebalancer uses `scontrol` and `sinfo`; set `-- --no-rebalance` on sites that restrict those commands. Partition, QOS and account default to the site's settings.

Set `FIN516_MAX_ARRAY_TASKS`, `FIN516_MAX_RUNNING`, `FIN516_MAX_CONCURRENT_JOBS` and `FIN516_MAX_CONCURRENT_CPUS` in the configuration file. For an individual request ceiling, pass `-- --max-task-cpus N --max-task-memory-gib N --max-task-minutes N`. Check the resulting plan with `--dry-run`; an undersized request may fail. `--chain-stages` and `--group-mode chain` serialize groups within the selected stages. Set `FIN516_SITE_SUBMIT_LIMIT` for the site’s accepted array submission size. Recognized submit-limit errors are retried for up to `FIN516_SUBMIT_LIMIT_WAIT_SECONDS` per node. See [config.example.env](config.example.env).

Run roots can live on separate filesystems. The preflight groups allocations by filesystem and uses the smaller of available filesystem space and any user quota reported by `quota`. It retains the full run-space budget on resume. Failed-task leftovers moved under `work/aside/` also occupy storage. A failed Python install can be retried before submission. Use a fresh work directory if the shared venv changes after jobs have been submitted. `output/main.pdf` holds the last successful publication for that work directory. An interrupted or completed prune blocks resume.

BLAS/LAPACK and OpenMP libraries, CPU dispatch and thread allocations can change results at the level of floating-point roundoff. Keep the reference thread allocations and inspect `work/environment.json` when comparing runs.

### 6. Isolated sandbox run

[acceptance/](acceptance/README.md) contains the sandbox used for the reference run: every Slurm job is rewritten to run in a bubblewrap sandbox without network access, with the stored results, ledger, tables, figures and PDF hidden from all stages except `comparison`, and every file access is traced and checked. It needs `bwrap` and `strace` on the compute nodes.

## Troubleshooting

- Missing Python package: install the pinned requirements using Python 3.13. Missing `lmodern.sty`, BibTeX or `gs`: install the requirements in [ENVIRONMENT.md](ENVIRONMENT.md).
- Existing build directory or changed configuration: select new `FIN516_BUILD_DIR` and `FIN516_WORK_DIR` locations.
- Missing stored input or changed numeric hash: restore the committed snapshot.
- Different PDF pixels: compare TeX, font and Ghostscript versions and inspect `comparison.json`.
- Missing cache or prediction in a run: inspect the failed task report under `work/failures/` and the upstream receipts.
- A resumed run refuses changed source: the one-command runner requires the same immutable release. See the direct launcher’s source-adoption rules in [pipeline/FULL_RUN.md](pipeline/FULL_RUN.md).

## Updating the source inventory

After an authorized manuscript revision, compile `paper/` and run `python replication/generate_manifest.py`. It discovers objects through the current `main.tex` include graph, reads labels and pages from `paper/build/main.aux`, uses the source-map table in `paper/sections/appendix_sources.tex` (not included in the compiled paper) for generator/input mappings, and groups only currently cited ledger ids. It does not assume a fixed number of appendix tables. `python replication/check_package.py --paper-dir paper` checks that live manuscript against the regenerated inventory. Missing mappings are explicitly marked `UNVERIFIED` for review.

Before distributing an updated package, update the manuscript/artifacts in `replication/paper/`, refresh the paper-source reference hashes and any newly required inputs, and rerun the checks. The default self-check validates the packaged snapshot. A later manuscript edit does not silently replace the snapshot.
