# Leadership and Predictable Repair in Bitcoin Spot-Perpetual Basis Deviations

This project studies one-second Binance BTCUSDT spot and perpetual prices. The paper asks which market opens large local basis gaps, how the two legs repair them, and whether prediction covers trading costs. The paper (36 pages; main text and references end on page 14) is in `paper/build/main.pdf`.

## Run everything

One command takes a fresh clone on a Slurm cluster to the finished paper PDF:

```bash
bash replication/run_all.sh --workdir /path/to/large/disk/fin516 --detach
```

### Requirements

The login node needs outbound internet access and Python 3.13. The compute nodes need Slurm, shared storage and TeX Live with pdfLaTeX, BibTeX, Latin Modern fonts and Ghostscript. The launcher uses `python3` or the interpreter set in `FIN516_PYTHON`, creates a shared venv and runs `pip install -r replication/requirements.txt`. See [the runtime requirements](replication/ENVIRONMENT.md).

The command runs these steps in order and writes everything below the work directory (put it on a large disk, for example your scratch space):

1. Preflight: Slurm commands, Python version, network, free space and quota.
2. Environment: the pinned Python dependencies in a shared virtual environment (`venv/`).
3. Data: the 278 archives of `raw_data_manifest.csv`, 95.4 GiB, downloaded with 8 connections and checked for size and SHA256 (`raw/`).
4. Pipeline: a read-only copy of this checkout (`release/`), then the launcher submits every stage to Slurm (`run/`).
5. Paper: the last stages build the PDF. The command prints its location together with the ledger, the result tables and the comparison summary, and copies the PDF to `output/main.pdf`.

Resume and status: run the same command again. Finished files and stages are verified and skipped. `bash replication/run_all.sh --workdir /path/to/large/disk/fin516 --status` prints the finished stages, the running jobs and any failed tasks. With `--detach` the monitor runs in the background under the login node’s process policy and writes `logs/run_all.log`. The monitor and `--status` copy the PDF atomically after verifying its receipt. The command exits with status 0 when the run succeeded, no comparison cell lies outside its class tolerance and the paper-precision verdict is PASS. It exits with status 1 for a pipeline or execution failure; a PDF with a verified receipt can still be published. It exits with status 2 when the run completed and the PDF was published but a cell lies outside its class tolerance or the paper-precision verdict is FAIL; the counts and report locations are printed first. Cells that are informational (listed in the summary as "informational cells") do not count. The same codes apply with `--local`.

Only the data: `bash replication/run_all.sh --workdir /path/to/large/disk/fin516 --from-stage data --download-only`. Use `--dry-run` to see the detailed Slurm plan from an empty work directory. Use `--to-stage preflight` to run only the checks. Scheduler partition, QOS, account, job limits and the module are set in one file, [config.example.env](replication/config.example.env): copy it to `<workdir>/config.env`. The launcher option `--prune` is off by default. When requested, it deletes receipt-verified generated data after a complete final comparison, including one that finds differences. A pruned run cannot be resumed.

### Run without Slurm

```bash
bash replication/run_all.sh --workdir /path/to/large/disk/fin516 --local
```

The local scheduler runs the same pipeline with the same package pins on one Linux machine. Allow about 270 GiB of free disk, Python 3.13, and the TeX tools listed above. The workload takes roughly 1,063 CPU hours and the largest task requests 64 GiB of RAM. Provide at least 64 GiB of RAM and leave room for the operating system. On 32 cores, 1,063 CPU hours is about 35 hours if the stage graph keeps the cores busy. Serial stages increase wall time. Different CPU counts or BLAS libraries can change floating-point roundoff.

Use `--local --detach` for a background run, `--local --status` to view tasks, and `--local --stop` to stop the scheduler. Run the same command again to resume. CPU and memory requests determine which tasks can run together. The scheduler checks memory use and warns about overruns by default, and `FIN516_LOCAL_ENFORCE_MEMORY=1` makes a memory overrun of more than 25% end the task. The default memory budget is 90% of the memory still available under the machine or container (cgroup) limit, and the start-up output and `--status` show the limit, the current usage and the budget. `--local-cpus`, `--local-mem-gib`, `FIN516_LOCAL_CPUS` and `FIN516_LOCAL_MEM_GIB` override the budgets; a value above the detected limit is refused unless `--allow-overcommit` is given. A value within the limit but above the memory remaining at start-up prints one warning line and the run continues. The default budget is also capped by the host's available memory. RSS monitoring is best-effort: shared memory can be counted more than once, processes outside the task tree can be missed and short peaks between samples can be missed, so it is not operating-system memory enforcement. See the [local scheduler settings](replication/README.md#run-without-slurm).

The [documentation index](docs/INDEX.md) lists the reader guides. The [full-run report](docs/FULL_RUN_REPORT.md) records one complete execution from the raw archives and its comparison with the delivered results.

## Contents

| Path | Content |
|---|---|
| `paper/build/main.pdf` | the paper |
| `replication/` | code, stored results, configuration, Slurm templates, claim map and run guide |
| `docs/` | reader guides; start with [docs/INDEX.md](docs/INDEX.md) |

## Quick start

Everything is run from the repository root. Details and expected output are in the [replication guide](replication/README.md).

**Run the stages manually** (Slurm cluster; `replication/run_all.sh` above does these steps for you).

```bash
# Prepare Python on the login node.
python3 -m venv /path/to/shared/venv
/path/to/shared/venv/bin/python -m pip install -r replication/requirements.txt

# raw archives laid out as in replication/raw_data_manifest.csv (download URLs and SHA256 listed there)
export RAW_ARCHIVES=/path/to/raw        # contains binance/spot/..., binance/futures/...
export NEW_RUN=/scratch/<user>/fin516-run   # new or empty directory

/path/to/shared/venv/bin/python replication/pipeline/run.py --raw-root "$RAW_ARCHIVES" --run-root "$NEW_RUN" \
    --max-running 8 --max-array-tasks 8 --dry-run      # print the plan; remove --dry-run to submit
```

Outputs are written below `$NEW_RUN`: result tables in `results/`, the rebuilt paper in `render/paper/` (`build/main.pdf`), per-task receipts in `work/receipts/`, and the comparison with the stored results in `work/comparison/` and `work/pdf_comparison/`.

## Resources

| Item | Amount |
|---|---|
| Raw archives | 95.4 GiB for 278 archives (public Binance data, 2020-01 to 2026-11) |
| Scratch space for the run | About 170 GiB (measured) |
| Free space to provide | About 270 GiB in total (raw archives plus run directory) |
| Compute | 39 stages, 276 Slurm jobs or arrays, and 3,532 tasks in the default plan (the reference run executed 3,193 tasks, because it ran stages F, H8 and H9 as one task each; the plan splits them into 219, 60 and 63 tasks) |
| Task limits | Largest request per task: 64 GiB of memory (stage DS), 8 CPUs (H18) and 12 hours (O and T). Stages F, GM and H18 request 32 GiB; C, H13, H16, H4, H8, H9, O and replacement request 24 GiB. |
| Array limits | Up to 32 elements and 8 simultaneous tasks per array (default, adjustable) |
| Concurrency targets | 32 tasks and 80 CPUs across arrays (default, adjustable), subject to scheduler limits |
| Reference allocation | 1,063 allocated CPU hours over the 3,192 tasks that have a receipt (the 3,193rd executed task, the comparison, has none). Allow 20 to 30 hours of computation in the reference configuration, plus queue and transfer time. |

The array widths, per-array throttle, concurrency targets and per-task ceilings above are the settings of our reference run; they are defaults, not requirements. Set them to fit your site in the configuration file (`FIN516_MAX_ARRAY_TASKS`, `FIN516_MAX_RUNNING`, `FIN516_MAX_CONCURRENT_JOBS`, `FIN516_MAX_CONCURRENT_CPUS`, `FIN516_SITE_SUBMIT_LIMIT`) and cap individual requests with `--max-task-cpus`, `--max-task-memory-gib` and `--max-task-minutes`; see the [run guide](replication/README.md#5-resources). Lower limits only make the run slower.

The [full-run report](docs/FULL_RUN_REPORT.md) records the measured run. The [resource guide](replication/README.md#5-resources) lists the Slurm features and settings for sites with smaller limits.

The [claim map](replication/CLAIMS.md) and [manifest](replication/MANIFEST.csv) identify the supporting tables, figures, ledger entries and scripts.
