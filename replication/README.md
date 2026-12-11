# Leadership and Predictable Repair in Bitcoin Spot-Perpetual Basis Deviations: replication package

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
| [MANIFEST.csv](MANIFEST.csv) | Current snapshot: 42 tables, 11 figures and 103 active in-text number families |
| [CLAIMS.md](CLAIMS.md) | Fifteen abstract/conclusion claims and supporting evidence |
| `paper/` | Manuscript source, frozen artifacts and ledger rows |
| `stored_results/` | Numerical inputs and text metadata |
| `code/01_data` through `code/06_paper_assets` | Selected computation sources grouped by stage; each stage has a README |
| [source_map.json](source_map.json) | Repository source to package mapping |
| [config.example.env](config.example.env), [config.py](config.py) | One configuration for data, results, Python and disposable build locations |
| [PIPELINE.md](PIPELINE.md), [slurm](slurm/README.md) | Raw-stage commands and recorded allocation requests |
| [NOT_INCLUDED.md](NOT_INCLUDED.md), [STORED_RESULTS_NOTES.md](STORED_RESULTS_NOTES.md) | Scope decisions and stored-result and source-copy inventory |
| [check_package.py](check_package.py) | Wording, paths, manifest, source and exact numeric-string checks |
| [generate_manifest.py](generate_manifest.py), [reconcile_originals.py](reconcile_originals.py) | Repeatable current-source inventory and optional source-to-package numeric audit |

## Requirements

The verified cluster environment is Python 3.13.9 from `anaconda3/2025.12`, TeX Live 2020 (pdfTeX 1.40.21), BibTeX, Ghostscript 9.54.0, Bash, git and tar. Python packages and their exact versions are pinned in [requirements.txt](requirements.txt). [ENVIRONMENT.md](ENVIRONMENT.md) records the actual versions and LaTeX packages.

On Adroit, `module load anaconda3/2025.12` provides the verified Python environment. On another machine, install Python 3.13 and run `python -m pip install -r replication/requirements.txt` in a new virtual environment, then install the LaTeX and Ghostscript dependencies listed in ENVIRONMENT.md. Pixel-identical PDF comparison depends on the recorded TeX/font/rendering versions. Raw neural-network reruns additionally require CPU PyTorch; its original version has not been recovered.

## Data availability / how to obtain data

Public sources are Binance BTCUSDT aggregate trades for spot and USD-M perpetual futures, and USD-M funding rates, January 2020 through November 2026 inclusive (83 months). Forecast evaluation uses 2021-2025 and January-November 2026. Public archive URL patterns are:

```text
https://data.binance.vision/data/spot/monthly/aggTrades/BTCUSDT/BTCUSDT-aggTrades-YYYY-MM.zip
https://data.binance.vision/data/futures/um/monthly/aggTrades/BTCUSDT/BTCUSDT-aggTrades-YYYY-MM.zip
https://data.binance.vision/data/futures/um/monthly/fundingRate/BTCUSDT/BTCUSDT-fundingRate-YYYY-MM.zip
```

Each archive has a neighboring `.CHECKSUM` file containing its SHA256. [Binance's public-data documentation](https://github.com/binance/binance-public-data) describes the schema, checksum convention and the change of spot timestamps to microseconds from January 2025. Preserve archive bytes, checksums and receipts: Binance may revise historical files. The price constructors handle timestamp units and exact duplicate records; 2026 uses the adapted constructor. The historic 2020-2025 archive-size estimate was about 96 GB compressed; the full 2026 extension was not remeasured. Historical derived caches occupied about 14 GB for RMS2, 85 GB for event/prediction caches and 8.8 GB for general features. Allow several hundred GB plus temporary decode space; these are planning estimates.

`fetch_manifest.py` enumerates the exact 249 monthly URLs and records each server-reported byte count using HEAD requests. [`acquire.py`](code/01_data/legacy/acquire.py) downloads the listed files and verifies their exchange SHA256 before atomic completion. Commands and output locations are in Path B. The provided [CSV manifest](raw_data_manifest.csv) and [JSON manifest](raw_data_manifest.json) record archived receipts and checksum evidence. Raw ZIPs and large derived caches are excluded from git. Path A needs only the small stored input copies already shipped here, with a historical selected-event extract retained as a supplemental derived result.

## Path A: rebuild the paper from stored results

Run these commands from the repository root. Choose a fresh output directory each time; the rebuild refuses to overwrite an existing nonempty directory.

```bash
module load anaconda3/2025.12
export PYTHONDONTWRITEBYTECODE=1
source replication/config.example.env
export FIN516_WORK_DIR="$(mktemp -d "${TMPDIR:-/tmp}/fin516-runtime.XXXXXX")"
export FIN516_BUILD_DIR="$(mktemp -d "${TMPDIR:-/tmp}/fin516-paper.XXXXXX")"
"$FIN516_PYTHON" replication/check_package.py
"$FIN516_PYTHON" replication/rebuild.py --output "$FIN516_BUILD_DIR"
```

On systems without environment modules, activate the environment above and omit the first command. Configuration derives the package location from the current directory; it contains no personal cluster paths. `FIN516_RESULTS_DIR` points to the inputs under `replication/stored_results`. The rebuild does not read the original `results/` directory.

Expected PDF: `$FIN516_BUILD_DIR/paper/build/main.pdf`. Logs: `reference_build.log`, `artifact_build.log`, `pdf_build.log`, `comparison.log`; detailed comparisons are in `comparison/comparison.json`. The command regenerates 1,973 numeric macro definitions, redraws 11 figures, rewrites the generated table fragments, compiles both reference and rebuilt sources, and compares them. Initial observed runtime was about 66 seconds; allow several minutes for slower storage/rendering. A successful run ends with:

```text
PASS: 40 pages, main text ends on page 14; table, ledger, text and pixel differences: 0
```

`check_package.py` separately checks exact numeric-column strings against hashes captured from original inputs, unchanged ledger value/display/macro cells, complete paper-label coverage and the stored-grid maximum of 85 events for `p92.posnet.maxn`. The figure and table generators use numerical sample-size comparisons for small-sample markers, and the provided disclosure labels preserve their behavior.

Maintainers can run `python replication/reconcile_originals.py --output AUDIT.json` from the original repository to compare every numeric cell, including mixed-type columns, against the original CSVs. That optional audit needs the original inputs; the commands above use only shipped copies.

The repository's original stored-results route is independently checked at a committed revision with:

```bash
bash docs/verify_build.sh HEAD
```

That command requires tracked repository results to match HEAD and retains its scratch comparison directory. It checks the repository build; `replication/rebuild.py` checks the standalone package build. PDF file hashes can change because of timestamps; acceptance requires identical page counts, page text, rendered pixels, figure pixels, table bytes and ledger bytes within each route. The clean-room comparison also checks the package PDF against the retained delivered PDF.

## Path B: rerun the full pipeline from raw data

Use the ordered stages and exact source interfaces in [PIPELINE.md](PIPELINE.md). Submit heavy work through the source-specific templates under `replication/slurm`. Each stage README lists its scripts, inputs, outputs and runtime evidence. `slurm/resources.json` identifies the original allocation request for every template. Queries of current queue/QOS limits determine allowed concurrency; template wall times are historical requests.

Start in a new data/work/results location, generate the public-data manifest, acquire and verify archives, construct second prices, events and causal features, fit the monthly models, evaluate delays and robustness, then regenerate paper assets. Keep development and 2026 output directories distinct. New estimates are an independent rerun of an already evaluated specification. Do not describe them as a new untouched holdout.

The complete raw-data pipeline has not been executed end to end for this package. Stage code and Slurm templates are provided. Historical warm-start/reference predictions, the original PyTorch environment, some operational setup and the original 2026 frozen-protocol authorization still need reconstruction before an unattended from-zero run. These known gaps are detailed in PIPELINE.md; Path A success does not certify them. Budget days to weeks of CPU/I/O and queue time for a full reconstruction; this is a planning range, not a measured runtime.

## Troubleshooting and verification scope

- Missing Python package: use the recorded module or install the exact pins. Missing `lmodern.sty`, BibTeX or `gs`: install the requirements in ENVIRONMENT.md.
- Existing build directory or changed configuration: select new `FIN516_BUILD_DIR` and `FIN516_WORK_DIR` locations. Compatibility links intentionally refuse silent retargeting.
- Missing stored input or changed numeric hash: restore the committed package snapshot. The rebuild checks the required current manuscript inputs.
- Different PDF pixels: compare TeX/font/Ghostscript versions and inspect comparison.json. The source files and table bytes should remain identical.
- Raw-stage missing cache, protocol token or old prediction: consult the explicit unresolved dependencies in PIPELINE.md; do not substitute a newer specification.

Verified scope: package self-check, exact stored numeric cells, regenerated macro/table values, the stored-results build and clean-room PDF comparison. The original route is verified by `docs/verify_build.sh`. Unverified scope: a complete raw-data rerun, reproducibility of original neural-network training across environments, and the historical one-time holdout access order.

## Updating the source inventory

After an authorized manuscript revision, compile `paper/` and run `python replication/generate_manifest.py`. It discovers objects through the current `main.tex` include graph, reads labels and pages from `paper/build/main.aux`, uses Appendix H for generator/input mappings, and groups only currently cited ledger ids. It does not assume a fixed number of appendix tables. `python replication/check_package.py --paper-dir paper` checks that live manuscript against the regenerated inventory. Missing mappings are explicitly marked `UNVERIFIED` for review.

Before distributing an updated package, update the manuscript/artifacts in `replication/paper/`, refresh the paper-source reference hashes and any newly required inputs, and rerun both builds. The default self-check validates the packaged snapshot. A later manuscript edit does not silently replace the snapshot or change the paper that Path A reproduces.
