# Leadership and Predictable Repair in Bitcoin Spot-Perpetual Basis Deviations: replication package

## Run everything

One command takes a fresh clone on a Slurm cluster to the finished paper PDF:

```bash
bash replication/run_all.sh --workdir /path/to/large/disk/fin516 --detach
```

It needs a Slurm cluster whose login node has outbound network access (compute nodes need none), the module `anaconda3/2025.12` (Python 3.13; change it with `FIN516_PYTHON_MODULE`), pdfLaTeX and BibTeX on the compute nodes, about 270 GiB free in the work directory, about 1,100 CPU hours and 20 to 30 hours of wall time with 8-wide job arrays.

The command runs these steps in order and writes everything below the work directory (put it on a large disk, for example your scratch space):

1. Preflight: Slurm commands, module, Python version, network, free space and quota.
2. Wheelhouse: the hash-locked offline wheels (`wheelhouse/`).
3. Data: the 278 archives of `raw_data_manifest.csv`, about 95 GiB, downloaded with 8 connections and checked for size and SHA256 (`raw/`).
4. Pipeline: a read-only copy of this checkout (`release/`), then the launcher submits every stage to Slurm (`run/`).
5. Paper: the last stages build the PDF. The command prints its location together with the ledger, the result tables and the comparison summary, and copies the PDF to `output/main.pdf`.

Resume and status: run the same command again. Finished files and stages are verified and skipped. `bash replication/run_all.sh --workdir /path/to/large/disk/fin516 --status` prints the finished stages, the running jobs and any failed tasks. With `--detach` the run continues after you log out; its log is `logs/run_all.log` in the work directory.

Only the data: `bash replication/run_all.sh --workdir /path/to/large/disk/fin516 --from-stage data --download-only`. Use `--dry-run` to print every step without running it. Scheduler partition, QOS, account, job limits and the module are set in one file, [config.example.env](config.example.env): copy it to `<workdir>/config.env`. The launcher option `--prune` is off by default; `--prune` after the final comparison deletes receipt-verified generated data, and such a run cannot be resumed.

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
| [MANIFEST.csv](MANIFEST.csv) | 42 table objects, 11 figures and 103 active in-text number families |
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

Software: Python 3.13.9 from the module `anaconda3/2025.12` (a site-specific Anaconda distribution; any environment with the pinned versions in [requirements.lock](requirements.lock) works), TeX Live 2020 (pdfTeX 1.40.21), BibTeX and Ghostscript 9.54.0. CPU-only PyTorch 2.15.0 comes from a hash-pinned wheelhouse: the ten wheel filenames and hashes are in [wheelhouse.lock](wheelhouse.lock) and [pipeline/torch_wheel_hashes.json](pipeline/torch_wheel_hashes.json), and wheel binaries are not stored in this repository.

Create the wheelhouse once on a host with network access (Python 3.13):

```bash
python replication/pipeline/download_wheelhouse.py --wheelhouse /path/to/wheelhouse
export FIN516_WHEELHOUSE=/path/to/wheelhouse
```

Compute nodes install from this directory offline. The launcher creates a virtual environment with `--system-site-packages`, installs the locked wheels with `--no-index --find-links "$FIN516_WHEELHOUSE"` and checks the base package versions with `pipeline/environment_smoke.py`. More detail is in [ENVIRONMENT.md](ENVIRONMENT.md).

Path B also needs a Slurm cluster with the module system and about 170 GiB of scratch space (see Resources).

## Data availability / how to obtain data

Public sources are Binance BTCUSDT aggregate trades for spot and USD-M perpetual futures, and USD-M funding rates, January 2020 through November 2026 inclusive (83 months). Forecast evaluation uses 2021-2025 and January-November 2026. Public archive URL patterns are:

```text
https://data.binance.vision/data/spot/monthly/aggTrades/BTCUSDT/BTCUSDT-aggTrades-YYYY-MM.zip
https://data.binance.vision/data/futures/um/monthly/aggTrades/BTCUSDT/BTCUSDT-aggTrades-YYYY-MM.zip
https://data.binance.vision/data/futures/um/monthly/fundingRate/BTCUSDT/BTCUSDT-fundingRate-YYYY-MM.zip
```

Each archive has a neighboring `.CHECKSUM` file containing its SHA256. [Binance's public-data documentation](https://github.com/binance/binance-public-data) describes the schema, checksum convention and the change of spot timestamps to microseconds from January 2025. Preserve archive bytes, checksums and receipts: Binance may revise historical files. The price constructors handle timestamp units and exact duplicate records; 2026 uses the adapted constructor. The historic 2020-2025 archive-size estimate was about 96 GB compressed; the full 2026 extension was not remeasured. Historical derived caches occupied about 14 GB for RMS2, 85 GB for event/prediction caches and 8.8 GB for general features. Allow several hundred GB plus temporary decode space; these are planning estimates.

`fetch_manifest.py` enumerates the 278 archive URLs (249 monthly inputs, with November 2026 spot as 30 daily files) and records each server-reported byte count and the exchange SHA256 from the neighboring `.CHECKSUM` file. [`acquire.py`](code/01_data/legacy/acquire.py) downloads the listed files and verifies their exchange SHA256 before atomic completion. Commands are in [Obtaining the raw data](#obtaining-the-raw-data). The provided [CSV manifest](raw_data_manifest.csv) and [JSON manifest](raw_data_manifest.json) list every archive with its size and SHA256. Raw ZIPs and large derived caches are excluded from git. Path A needs only the stored inputs shipped here.

The integrated manifest records 278 physical ZIPs for 249 logical month/market
inputs: November 2026 spot uses 30 daily archives in place of its monthly ZIP.
Stage R rehashes the actual files and records the input inventory of the run without downloads.

## Obtaining the raw data

The 278 archives (about 95.4 GiB) are listed in `raw_data_manifest.json` (same rows as the CSV). From the repository root, on a host with network access:

```bash
module load anaconda3/2025.12            # or any Python 3.10+ with `requests`
export FIN516_RAW_DIR=/path/with/about/100GiB/free    # archives are stored below binance/
export FIN516_DATA_DIR=/path/for/receipts             # receipts: manifests/results/**
python replication/code/01_data/legacy/acquire.py --workers 8
```

`acquire.py` reads the shipped `raw_data_manifest.json` by default (`--manifest FILE` selects another list). It downloads each ZIP to a `.part` file, resumes an interrupted file with an HTTP range request, checks the byte count and the SHA256 from the exchange `.CHECKSUM`, then renames the file and writes a receipt. Re-running skips files that already have a receipt, and it refuses to overwrite an existing unverified file.

To regenerate the URL list from the live site, run `python replication/fetch_manifest.py --output NEW_FILE.json`; it writes a list in the same layout (add `--spot-2026-11 monthly` to list the monthly November 2026 spot archive instead of the 30 daily files). The shipped list is the one the pipeline stages are registered for.

The pipeline reads only these 278 archives. After downloading, point Path B at the same directory (`--raw-root`, which contains `binance/`); stage R recomputes every size and SHA256 and compares them with `raw_data_manifest.json`.

## Path A: rebuild the paper from stored results

Run from the repository root. Use a fresh output directory each time; the rebuild refuses a non-empty directory. This is a small job (about one minute); on a cluster run it inside an allocation.

```bash
module purge; module load anaconda3/2025.12      # or activate an equivalent environment
export PYTHONDONTWRITEBYTECODE=1
export FIN516_WORK_DIR="$(mktemp -d "${TMPDIR:-/tmp}/fin516-runtime.XXXXXX")"
export FIN516_BUILD_DIR="$(mktemp -d "${TMPDIR:-/tmp}/fin516-paper.XXXXXX")"
python replication/check_package.py
python replication/rebuild.py --mode stored --output "$FIN516_BUILD_DIR"
```

Expected PDF: `$FIN516_BUILD_DIR/paper/build/main.pdf`. Logs: `reference_build.log`, `artifact_build.log`, `pdf_build.log`, `comparison.log`; details in `comparison/comparison.json`. The command regenerates the numeric macros, redraws 11 figures, rewrites the generated table fragments, compiles the reference and rebuilt sources and compares them. A successful run ends with:

```text
PASS: 40 pages, main text ends on page 14; table, ledger, text and pixel differences: 0
```

`check_package.py` checks exact numeric-column strings against stored hashes, unchanged ledger cells, complete paper-label coverage and the stored-grid maximum of 85 events for `p92.posnet.maxn`. `python replication/pipeline/static_gate.py` validates the launcher graph, imports and Slurm templates (`--skip-sbatch` skips the Slurm `--test-only` calls).

## Path B: run the full pipeline from the raw archives

### 1. Raw archives

Place the archives under one read-only directory `RAW_ARCHIVES` (see [Obtaining the raw data](#obtaining-the-raw-data)) so that each file sits at the `path` given in [raw_data_manifest.csv](raw_data_manifest.csv), for example `RAW_ARCHIVES/binance/spot/monthly/aggTrades/BTCUSDT/BTCUSDT-aggTrades-2020-01.zip`. The `url` column gives the public download address and the `sha256` column the expected hash. Other files in the directory are ignored.

### 2. Launch

From an immutable (read-only) checkout of this repository, with `FIN516_WHEELHOUSE` exported as above and `NEW_RUN` a new or empty directory on scratch storage:

```bash
python replication/pipeline/run.py --raw-root "$RAW_ARCHIVES" --run-root "$NEW_RUN" \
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

About 1,100 CPU hours (1,063 allocated CPU hours measured over 3,192 tasks), 170 GiB of scratch space for the run directory, and 20 to 30 hours of wall time with arrays of width 8 (`--max-array-tasks 8`). Memory requests per stage are in [pipeline/stages.json](pipeline/stages.json); the largest are 24 GiB per task (H4, H8, H9, H13, C, H16 and the replacement stage). Compute nodes need no network. Slurm limits on submitted jobs apply; the launcher waits when the per-user submit limit is reached and caps concurrent tasks and CPUs (`--max-concurrent-jobs`, `--max-concurrent-cpus`).

### 6. Isolated sandbox run

[acceptance/](acceptance/README.md) contains the sandbox used for the reference run: every Slurm job is rewritten to run in a bubblewrap sandbox without network access, with the stored results, ledger, tables, figures and PDF hidden from all stages except `comparison`, and every file access is traced and checked. It needs `bwrap` and `strace` on the compute nodes.

## Troubleshooting

- Missing Python package: use the recorded module or install the exact pins. Missing `lmodern.sty`, BibTeX or `gs`: install the requirements in [ENVIRONMENT.md](ENVIRONMENT.md).
- Existing build directory or changed configuration: select new `FIN516_BUILD_DIR` and `FIN516_WORK_DIR` locations.
- Missing stored input or changed numeric hash: restore the committed snapshot.
- Different PDF pixels: compare TeX, font and Ghostscript versions and inspect `comparison.json`.
- Missing cache or prediction in Path B: inspect the failed task report under `work/failures/` and the upstream receipts.
- A resumed run refuses changed source: use a fresh run root, or see "Resume after a fix" in [pipeline/FULL_RUN.md](pipeline/FULL_RUN.md).

## Updating the source inventory

After an authorized manuscript revision, compile `paper/` and run `python replication/generate_manifest.py`. It discovers objects through the current `main.tex` include graph, reads labels and pages from `paper/build/main.aux`, uses Appendix H for generator/input mappings, and groups only currently cited ledger ids. It does not assume a fixed number of appendix tables. `python replication/check_package.py --paper-dir paper` checks that live manuscript against the regenerated inventory. Missing mappings are explicitly marked `UNVERIFIED` for review.

Before distributing an updated package, update the manuscript/artifacts in `replication/paper/`, refresh the paper-source reference hashes and any newly required inputs, and rerun both builds. The default self-check validates the packaged snapshot. A later manuscript edit does not silently replace the snapshot or change the paper that Path A reproduces.
