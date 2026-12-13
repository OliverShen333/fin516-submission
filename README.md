# Leadership and Predictable Repair in Bitcoin Spot-Perpetual Basis Deviations

This project studies one-second Binance BTCUSDT spot and perpetual prices. The paper asks which market opens large local basis gaps, how the two legs repair them, and whether prediction covers trading costs. The paper (40 pages; main text and references end on page 14) is in `paper/build/main.pdf`.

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

Only the data: `bash replication/run_all.sh --workdir /path/to/large/disk/fin516 --from-stage data --download-only`. Use `--dry-run` to print every step without running it. Scheduler partition, QOS, account, job limits and the module are set in one file, [config.example.env](replication/config.example.env): copy it to `<workdir>/config.env`. The launcher option `--prune` is off by default; `--prune` after the final comparison deletes receipt-verified generated data, and such a run cannot be resumed.

Deliver `replication/`, this `README.md`, the public `docs/` directory and `paper/build/main.pdf`. The [documentation index](docs/INDEX.md) lists the reader guides. Internal working files are not part of the delivery.

## Contents

| Path | Content |
|---|---|
| `paper/build/main.pdf` | the paper |
| `replication/` | code, stored results, configuration, Slurm templates, claim map and the two reproduction paths |
| `docs/` | reader guides; start with [docs/INDEX.md](docs/INDEX.md) |

## Quick start

Everything is run from the repository root. Details and expected output are in the [replication guide](replication/README.md).

**Path A: rebuild the paper from the stored results** (about one minute, one CPU node).

```bash
module purge; module load anaconda3/2025.12      # or an environment with the pins in replication/requirements.lock
export PYTHONDONTWRITEBYTECODE=1
export FIN516_WORK_DIR="$(mktemp -d "${TMPDIR:-/tmp}/fin516-runtime.XXXXXX")"
export FIN516_BUILD_DIR="$(mktemp -d "${TMPDIR:-/tmp}/fin516-paper.XXXXXX")"
python replication/check_package.py
python replication/rebuild.py --mode stored --output "$FIN516_BUILD_DIR"
```

The build ends with `PASS: 40 pages, main text ends on page 14; table, ledger, text and pixel differences: 0` and writes `$FIN516_BUILD_DIR/paper/build/main.pdf`.

**Path B: recompute everything from the raw Binance archives** (Slurm cluster).

```bash
# one-time: build the offline wheelhouse on a host with network access
python replication/pipeline/download_wheelhouse.py --wheelhouse /path/to/wheelhouse
export FIN516_WHEELHOUSE=/path/to/wheelhouse

# raw archives laid out as in replication/raw_data_manifest.csv (download URLs and SHA256 listed there)
export RAW_ARCHIVES=/path/to/raw        # contains binance/spot/..., binance/futures/...
export NEW_RUN=/scratch/<user>/fin516-run   # new or empty directory

python replication/pipeline/run.py --raw-root "$RAW_ARCHIVES" --run-root "$NEW_RUN" \
    --max-running 8 --max-array-tasks 8 --dry-run      # print the plan; remove --dry-run to submit
```

Outputs are written below `$NEW_RUN`: result tables in `results/`, the rebuilt paper in `render/paper/` (`build/main.pdf`), per-task receipts in `work/receipts/`, and the comparison with the stored results in `work/comparison/` and `work/pdf_comparison/`.

## Resources for Path B

| Item | Amount |
|---|---|
| Raw archives | 96 GiB (public Binance data, 2020-01 to 2026-11) |
| Scratch space for the run | 170 GiB |
| Compute | about 1,100 CPU hours in 3,192 Slurm tasks |
| Wall time | 20 to 30 hours with arrays of width 8 |
| Memory | up to 24 GiB per task |
| Software | Slurm, Python 3.13.9 (`anaconda3/2025.12` module), TeX Live 2020, Ghostscript 9.54, CPU-only PyTorch 2.15.0 from a hash-pinned wheelhouse |

The [claim map](replication/CLAIMS.md) and [manifest](replication/MANIFEST.csv) identify the supporting tables, figures, ledger entries and scripts.
