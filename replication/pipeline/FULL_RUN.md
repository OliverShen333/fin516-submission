# Launcher reference

The launcher `pipeline/run.py` submits the numerical task graph and the paper build to Slurm and finishes with a comparison against the stored results. The [replication README](../README.md) gives the quick start with `run_all.sh`, which prepares the environment and the raw archives and then calls this launcher. This page describes the launcher itself: invocation, options, resources, directory layout, isolation and resume. The stage interface is in [CONTRACTS.md](CONTRACTS.md).

## Invocation

Run the launcher from a read-only checkout with the interpreter of a shared virtual environment prepared with Python 3.13 and `pip install -r replication/requirements.txt`. `RAW_ARCHIVES` is the directory that contains the `binance/` subtree of raw archives, and `NEW_RUN` is a new or empty directory:

```bash
/path/to/shared/venv/bin/python replication/pipeline/run.py --raw-root "$RAW_ARCHIVES" --run-root "$NEW_RUN" --max-running 8 --max-array-tasks 8 --prune
```

The environment job checks the installed package versions and the paper tools on the compute node. Leave partition and QOS unset to use the Slurm defaults, or set them with `--partition`, `--qos` and `--account`. No numerical work runs on the login node. With `--dry-run` the launcher prints the task graph and creates no output and submits no job.

| Option | Meaning |
|---|---|
| `--run-root`, `--raw-root` | Run directory (new or empty) and raw archive root (read only) |
| `--dry-run` | Print the plan only |
| `--resume` | Continue a run: active jobs and matching outputs are kept (see Resume) |
| `--prune` | After a successful final comparison, delete receipt-verified generated data (see Disk and pruning) |
| `--through STAGE`, `--only STAGES`, `--start-month`, `--end-month` | Restrict the stages or the month range |
| `--smoke`, `--input-data DIR` | Bounded smoke run on a supplied generated data tree. Its receipts are labelled as smoke receipts and do not establish complete-paper results |
| `--max-array-tasks N` | Tasks per submitted array group (default 8 for `run.py`; `run_all.sh` sets 32). A started stage keeps its recorded size |
| `--max-running N` | Optional hard ceiling on the simultaneous tasks of each array (`%N`) |
| `--max-concurrent-jobs N`, `--max-concurrent-cpus N` | Launcher-side caps on tasks and CPUs running at once across all arrays (defaults 32 and 80) |
| `--group-mode parallel\|chain`, `--chain-stages A,B` | `parallel` (default): a group waits only for the groups it depends on; `chain`: each group waits for the previous group of its stage; `--chain-stages` chains only the named stages |
| `--site-submit-limit N`, `--submit-limit-wait-seconds S` | Largest array group the site accepts, and the longest wait per node when a recognised submit-limit rejection blocks `sbatch` |
| `--max-task-cpus N`, `--max-task-memory-gib N`, `--max-task-minutes N` | Cap the request of an individual task |
| `--max-dependencies N` | Longest dependency list given to one `sbatch` after transitive reduction; longer lists go through join jobs |
| `--rerun-stages A,B`, `--adopt-source-change`, `--source-change-reason TEXT` | Resume after a source change (see Resume) |
| `--legacy-chunk-size N` | Group size of started stages whose job index has no recorded size (default 8) |
| `--rebalance`, `--no-rebalance` | Adjust the array throttles of the run in the background (default on) |

## Exit status of `run_all.sh`

| Status | Meaning |
|---|---|
| 0 | The run succeeded, no comparison cell lies outside its class tolerance and the paper-precision verdict is PASS |
| 1 | A pipeline or execution failure |
| 2 | The run completed and the PDF was published, but `summary.failed` of `comparison.json` is above 0 or the paper-precision verdict is FAIL |

Status 2 is also used by `run_all.sh` for a missing configuration file or a rejected command-line option, before anything runs. The PDF is published, after its receipt check, before the process exits. Informational cells (status INFO in `cells.csv.gz`) are listed and counted on their own line and do not enter `summary.failed`. `bash replication/run_all.sh --help` lists the three codes.

## Local scheduler budget

With `--local`, the default memory budget is 90% of the memory still available: the cgroup limit minus the current usage (`memory.current` for cgroup v2, `memory.usage_in_bytes` for v1), the smallest remainder over the nested levels, or the available physical memory when no cgroup limit applies. The start-up output and `--local --status` print the limit, the current usage and the budget. `--local-cpus` and `--local-mem-gib` (or `FIN516_LOCAL_CPUS` and `FIN516_LOCAL_MEM_GIB`) above the detected hard limit end with an error unless `--allow-overcommit` is given. RSS monitoring is best-effort: shared memory can be counted more than once, processes outside the task tree can be missed and short peaks between samples can be missed, so it is not operating-system memory enforcement.

`work/submission.json`, `work/job_index.json`, the task JSON and Slurm files, task logs, receipts and failure reports identify every job. A failed task has no success receipt.

## Stage order

The authoritative graph is [stages.json](stages.json), with the command expansion in [adapters.py](adapters.py) and [sensitivity_tasks.py](sensitivity_tasks.py). In short:

1. `init` creates the writable parents and the compatibility imports; `environment` builds the locked runtime offline.
2. The data stages inventory the raw archives (249 logical month and market inputs in 278 ZIP files) and build prices, raw daily counts, funding, RMS features, one chronological event catalogue, outcomes, the formation, continuous, event and signal features, and the K5 and K1 lags. `FE` builds the dated fee tables from the versioned fee evidence in the repository.
3. The historical stages fit the missing-data, driver and regime comparisons (`H4`, `H8`, `H9`) and compute the information-coefficient, composition, collinearity and convergence outputs (`C`).
4. The model stages run the model selection, fits and evaluation (`H13`, `H16`, `H17`, `M`) with disjoint arrays for the training windows, and the general-model stages (`G`, `H18`, `GM`) add the general feature set and the paired diagnostics.
5. The trading stages build the delay caches, the gross and net grids and the calibration (`T`), the 2026 prediction months and tables (`O`), the post-processing and descriptive tables (`O_post`, `O_descriptive`) and the cumulative returns (`cumret`).
6. The robustness stages run the referee analyses (`Q1`, `Q2`), the model diagnostics and attribution (`MD`), the stability analyses (`S1`) and the sensitivity analyses (`S2`). `DS` writes the data summary.
7. `claims` checks the literal claims, `L` recomputes the ledger from the generated tables and the shared protocol file, `A` rebuilds the figures and tables, `PDF` compiles the paper and `comparison` reports the differences from the stored results.

The shared method protocol (`protocol.json`) holds 12 training months, a 3,600-second purge and three-day monthly blocks. The float32 prediction rule applies only to declared prediction arrays and columns; coefficients, point metrics, counts, outcomes and printed digits keep their own class tolerances (see [TOLERANCES.md](../code/06_paper_assets/TOLERANCES.md)).

## Resources

The default plan has 39 stages, 276 Slurm submissions (jobs or arrays) and 3,532 tasks. The run directory needs about 170 GiB, the raw archives are 95.4 GiB, and about 270 GiB of free space covers both. The reference run used 1,063 allocated CPU hours.

Requests are scheduling data in `stages.json` and in the task builders. The largest request of one task is 64 GiB of memory (stage `DS`), 8 CPUs (`H18`) and 12 hours (`O` and `T`). Memory groups:

| Memory per task | Stages |
|---|---|
| 64 GiB | `DS` |
| 32 GiB | `F`, `GM` (its largest tasks), `H18` |
| 24 GiB | `C`, `H13`, `H16`, `H4`, `H8`, `H9`, `O`, `replacement` |
| 16 GiB | `E_features`, `E_catalogue`, `H17`, `M`, `T`, `Q1`, `S2`, `O_post`, `O_descriptive`, and parts of `Q2`, `S1` and `MD` (up to 10 GiB) |
| 8 GiB or less | `R`, `D`, `DA`, `E_outcomes`, `G`, `cumret`, `A` and the remaining stages |

Time limits are 12 hours for `O` and `T`, 3 hours for `H8`, `H17`, `M`, `H18`, `GM` (largest tasks), 4 hours for `H4`, `H9`, `C`, `Q1`, `Q2`, `MD`, `S1`, `S2`, `O_post` and `O_descriptive`, and shorter limits elsewhere. The array width and the concurrency caps are defaults that you can lower. Changing a request never changes the numerical source hash of a stage and never makes a stage stale. A job that is already submitted keeps its request; raise a pending job with `scontrol update JobId=<id> MinMemoryNode=<MB> TimeLimit=<HH:MM:SS>`.

## Disk and pruning

The raw archives stay read-only. The run directory holds the generated data, the results and the receipts. Prices and features are consumed by later stages (the general-model, trading and sensitivity stages and the raw tick audits), so generated data cannot be deleted before the final registered consumer has finished.

With `--prune`, a final task verifies each recorded generated-data file against its receipt before deleting it. The task runs after the final comparison writes a successful receipt, including when the comparison finds differences. An execution failure or incomplete comparison prevents cleanup. It keeps symbolic-link inputs untouched (it does not follow input links), and retains all results, logs and receipts, and writes `work/prune.json`. A pruned run cannot be resumed; use a fresh run. Pruning reduces the retained disk after the run; it does not lower the peak during the run.

## Run directory

`NEW_RUN` contains:

| Directory | Content |
|---|---|
| `data/` | Generated data (prices, features, signal datasets, predictions) |
| `results/` | Result tables of every stage |
| `paper/`, `render/` | Ledger, figures, tables and the rebuilt paper (`render/paper/build/main.pdf`) |
| `work/receipts/`, `work/failures/` | One JSON receipt per succeeded task, and the failure report of a failed one |
| `work/tasks/`, `work/logs/`, `work/task-locks/` | Task files, Slurm logs, task locks |
| `work/submission.json`, `work/job_index.json` | Submissions and the group layout of every stage |
| `work/research_layout/` | Compatibility links that give the research code its original directory names |
| `work/source_change_log.json` | Source adoptions and link refreshes |
| `work/comparison/`, `work/pdf_comparison/` | Cell comparison (`cells.csv.gz`, `comparison.json`, `report.txt`, `paper_precision.*`) and PDF comparison |
| `aside/` | Files moved away from a failed task before a retry (see below) |

## Isolation

The harness in [acceptance](../acceptance/README.md) runs the launcher and every job inside a `bubblewrap` sandbox with the network, IPC, PID and UTS namespaces unshared and the root file system read-only. The release tree, the raw archives and the virtual environment are read-only; only the run directory is writable. The stored results, the paper ledger, tables, figures and build, and the numeric reference files are hidden by empty overlays for every stage except `comparison`. Every file access is traced with `strace -f` and classified by an allowlist; a violation or a lost trace makes the job exit with status 97 so that dependent jobs do not start. A self-test of deliberate forbidden reads and writes checks that the sandbox refuses them. Environment variables alone do not isolate a run: use fresh HOME, cache and temporary directories inside the run directory.

## Resume

Run the same command again with `--resume` to continue. The launcher keeps active jobs and matching outputs, submits only the task indices without a validated success receipt, and never deletes or cancels anything.

**Dependencies.** One function (`resolve_dependency`) decides the dependency on each producer node, in this order. (a) The job is live in `squeue` (pending, running, suspended, completing, configuring): keep `afterok`. (b) Otherwise, if every task receipt of the node exists, carries the current numerical hash of its stage and (for a node submitted in this launch) was written by the job the launcher submitted, the dependency is satisfied and `afterok` is dropped, even when Slurm no longer lists the job; a node reused from an earlier launch is accepted by the resume rules. (c) Otherwise, if `sacct` reports FAILED, CANCELLED, TIMEOUT, OUT_OF_MEMORY or NODE_FAIL, the launcher stops and names the node, the job and the state. (d) Otherwise (unknown job, missing or mismatching receipts) it stops and names the node. Receipts are verified for the one node. The decision repeats on every pass of the submit-budget wait loop. Receipts carry `array_job_id` next to `job_id`, because every task of an array has its own `SLURM_JOB_ID`.

**Source drift.** On `--resume` the launcher compares every completed receipt of a selected stage with the current numerical hash of that stage. A difference stops the launch and names the stage, its changed files and the downstream stages, unless one of these options is given:

- `--rerun-stages A,B` marks A, B and everything downstream stale. They are submitted again and the rest keeps its receipts. A rerun starts the stage scripts over the existing outputs; writers that refuse to overwrite (exclusive create, for example `fee_inputs.py`, the convergence and general-model writers, and the `final23_models/pipeline.py` logs) fail until the old outputs of that stage have been moved aside.
- `--adopt-source-change --source-change-reason "..."` accepts the new numerical hash for drifted stages that are not rebuilt. The old and new hash, the changed files, the reason and the user go to `work/source_change_log.json`, and the adoption is remembered for later launches.

A stale stage that still has an active job stops the launch. A live task continues to run from its own checkout, so keep that checkout unchanged until the task finishes. Use a separate checkout for each source version.

**Task list changes.** For a never-started stage whose cancelled jobs used a different task count, name the stage in `--resume --rerun-stages`; the recorded group size is retained. Active stale jobs or existing receipts with an incompatible group layout still prevent the change. Check for partial outputs before a retry. A stage that was run as a single task can be verified with its original command, after you review the numerical difference and, if appropriate, adopt the source change with a documented reason.

**Research-layout links.** `init` creates absolute links under `work/research_layout` into the checkout. On `--resume` from a different checkout, `pipeline/layout_links.py` compares each link with the expected target (`source_map.json`). It first verifies that every new target exists and that every numerical file below it is byte-identical to the file below the old target; if the old checkout is no longer readable, the new file is compared with the hash recorded in the receipts, and a numerical file without a recorded hash is listed as unverified. Any difference refuses the launch with the list and changes nothing. Otherwise each link is replaced atomically, the old and new targets are written to `work/layout_relink_<time>.json`, and a `layout_relinked` event goes to `work/source_change_log.json`. The launcher refuses to refresh the links while any job of the run is live, names the jobs, and never cancels them. `--dry-run --resume` only reports. The links are absolute because the run directory and the checkout have no fixed relative position.

## Group sizes and concurrency

**Chunking.** The first launch that plans a stage records its group size in every `work/job_index.json` entry (`chunk`, `throttle`) and in `work/submission.json` (`chunk_size`, `throttle`, `group_mode`). On `--resume`, every stage that already has a job-index entry keeps that size, so group names, receipts and the active-job reuse check stay valid. Entries without a recorded size are read with `--legacy-chunk-size`; the launcher checks that the regrouped task counts equal the recorded ones. A new `--max-array-tasks` applies only to stages without a job-index entry. A group cannot exceed 100 tasks (the per-user submit limit).

**Independence rule.** A group depends on the groups that contain the tasks named in the `depends` lists of its tasks and on every group of each stage listed in `depends` of that stage in `stages.json`. Tasks without a declared edge are independent. Selection, freezing, per-window fit before evaluation, merge and reduction steps, the catalogue and every ordering of the task lists are declared edges. Singleton stages are one group.

**Throttle.** Two arrays can run together only if neither depends on the other, so the arrays that run at one time form an antichain of the group graph. For a new array with n tasks of c CPUs the launcher computes `%N = max(1, min(n, floor(J*n/Sj), floor(C*n/Sc)))`. J and C are the caps (`--max-concurrent-jobs`, `--max-concurrent-cpus`) minus what incomparable arrays that are already active can still use (their recorded `throttle`). Sj and Sc bound the total tasks and CPUs of any set of incomparable arrays that includes this one. A task of 4 CPUs counts 4 against the CPU cap. Slurm still enforces the QOS limits, so these values only shape fairness.

## Leftovers of failed tasks

A task that fails after it wrote some files has no receipt, and exclusive writers (atomic parquet, month records such as `checks/inputs_slopes_<month>.json`, step logs `work/logs/models_<stage>/<step>_*`) stop with `FileExistsError` when the retry finds them. `pipeline/aside.py` moves such files out of the way; it never deletes.

- When: the launcher does it for every task it is about to submit without a valid receipt, before `sbatch` (a dry run only reports it, as an `aside` key on the plan line). The task wrapper does it again at the start of a task that ran before, after the task lock is taken.
- What: every file below the declared `outputs` or `parents` of the task (narrowed to the month and market of the payload), including atomic-write staging names, and the step logs of its `final23_models/pipeline.py --step N` command, that no valid receipt lists. Files go to `<run root>/aside/<UTC time>/<task label>/<path relative to the run root>`. `<UTC time>/<task label>.manifest.json` lists the task, the reason, who moved them (launcher or task, job id), and the path, size, SHA256 and new location of every file.
- Never moved: a file listed by any valid receipt, a symbolic link, run bookkeeping (receipts, failures, task files, task locks, job index, environment, aside folders), a file older than the `init` receipt, and a file that a live neighbour may own (another task that covers it by its declared paths and month and whose lock is held or whose job is running). Such a file is reported as deferred and stays.
- Refused (the launch stops, or a dry run warns, and nothing is moved for that task): an unreadable receipt, or an unreceipted file below the declared output of a task of another stage that has a valid receipt.
- Locks: a task takes its task lock and then the run-wide `work/aside.lock`; the mover holds the aside lock while it probes the other task locks and moves. `python pipeline/aside.py --run-root R [--apply]` lists, or moves, the leftovers of every task without a receipt.
- The receipt guard `Receipt output changed` and the other integrity checks are not affected. The launcher hashes files up to 1 GiB on the login node; larger files are moved and listed without a hash.

## Directories a task writes into

A task writes only into directories that the launcher or the task wrapper made for it: the `parents` of its stage in `stages.json`, the child directories `tables`, `parts`, `checks`, `qc`, `report`, `logs`, `monthly` and `predictions` below every `S1` and `S2` parent, and, for `Q1`, `Q2` and `MD`, the directories of `code/05_sensitivity/tasks.py:initialize`. A writer must not assume a directory that was created by hand: for example `sensitivity.compute` writes below `data/derived/signal_dataset_v1/wf_v32_sensitivity`, which the stage declares.

`pipeline/path_preflight.py` reads the scripts of every task with the `ast` module (nothing is run). It follows module constants, f-strings, `Path` joins, `.parent`, small helper functions, loops over listed directories, `from module import name`, and the options and root replacements of the stages that run without a task list (`claims`, `L`, `A`, `comparison` and the paper build). For every write (`to_parquet`, `to_csv`, `write_text`, `open(..., 'w')`, `np.save`, `savefig`, copies, renames and symbolic links) it checks that the directory exists when the task starts: it is declared (or is an ancestor of a declared directory, or a wrapper child directory), or the task's own scripts make it, or an earlier task of the plan makes it. A name that the code computes at run time never proves that a specifically named directory exists. The launcher runs the check after planning, for the stages that still have pending nodes. A real launch refuses before any `sbatch`, naming the file, line and path and asking you to add the directory to the stage parents in `pipeline/stages.json`; a dry run prints `path-preflight: WARNING a real launch would refuse` and continues. `pipeline/static_gate.py` runs the same check on the whole graph, compares the tables inside `path_preflight.py` with `pipeline/task.py`, and checks that every ledger input is produced by a stage that stage `L` waits for. `python pipeline/path_preflight.py [--stages S2,A] [--json out.json] [--all]` lists the result by hand.

Declaring a parent makes the launcher create it, makes every later task of the stage list its files in its receipt, and lets the leftover rule move unreceipted files of a failed task from it. A `mkdir` in a script counts as creating a directory for this check, so a writer that creates a directory of its own should also be declared; the report lists such directories separately. Reads are only reported (`reads_report` in `path_preflight.py`): each read path must be written by an earlier task of the plan, lie below a declared parent of an earlier stage, or exist in the run.

## Import resolution

A task runs `python <package>/<script>`. Python puts the script directory first on `sys.path`, and most scripts then insert the package root in front of it (their header loads `config`). A module that does `from pipeline import X` therefore gets the package `pipeline/` and not a file `pipeline.py` next to it.

`pipeline/import_resolution.py` reproduces the import resolution of every script the package runs, without running anything. It uses the path set by the wrapper and by the script header (insertions, appends, the research layout of `source_map.json` as `config.prepare_layout` builds it), every top-level import of every module that the script loads (module level in execution order, function bodies afterwards; a module cached in `sys.modules` stays cached), and the file the author meant (the file named by the importing module's own path insertion, else its sibling, else the package root). A finding is `conflict` (the resolved file differs from the intended one), `ambiguous` (several local files carry the name and the path order decides), `unresolved` (the name exists in the package but is not on the path of the script) or `shadows_stdlib`.

- The static gate fails on any finding that is not listed, with a reason, in `pipeline/import_resolution_reviewed.json`; a listed entry that no longer matches a finding also fails.
- The launcher runs the same check for the scripts of the pending stages after the path preflight and refuses before any `sbatch` (a dry run prints `import-preflight: WARNING ...` and continues).
- The entry modules of the event-definition and forward-fill sensitivity are named `event_def_sens/event_def_pipeline.py` and `ffill_entry/ffill_pipeline.py` so that they do not collide with `pipeline/`; `source_map.json` keeps the original names as keys, so the research layout still offers them.
- A script that needs `figstyle` does not look for it below the layout's `paper/` (that directory is the writable run directory and holds no shipped file): `04_trading/cumret/compute.py` imports it from `code/06_paper_assets/figures`.

## Receipt outputs and source binding

**Receipt outputs.** Tasks of one stage run at once under a shared parent directory, so a receipt lists only files that belong to its task and are final (`pipeline/receipt_outputs.py`). Atomic-write staging names are never listed: `.name.pid.uuid.tmp`, `.name.random.partial`, `.name.random.tmp`, `.name.tmp`, `name.ext.tmp`, `name.tmp.pid`, `name.ext.part` and the `..._stage_<uuid>` directory. A task whose payload names a month (`D`, `DA`, `E_features`, `E_outcomes`) lists only the files of that month (and market) below its declared parent, and fails if it produced none. A task with declared outputs lists exactly those. Any other task lists its parent directory without staging names and skips a file that changes while it is being read. Prerequisite verification is strict: every real output must exist and match a hash recorded by one of the prerequisite receipts (a shared file that a later task rewrote has several recorded versions), and each file is hashed once. A missing or changed final output stops the task.

**Source binding.** A receipt records two source hashes. The numerical hash covers one stage: the roots listed for it in `pipeline/numerical_scopes.json` (the code directories and files of the stage plus the shared roots `config.py`, `pipeline/protocol.py`, `pipeline/protocol.json` and `pipeline/model_kernel.py`). The tests in `tests/receipts_and_source_binding` check the scopes: the import and path-literal closure of every stage must stay inside its roots, so adding an import to a stage requires adding its root. The infrastructure hash covers every other `*.py` file (`pipeline/*.py` such as `task.py`, the launcher and the adapters, and `tests/`) and `pipeline/*.json` other than the protocol. The protocol and lock hashes are strict for the whole run. An infrastructure change never rejects a receipt; it is recorded in the receipt and in `work/source_change_log.json`. A receipt with a whole-tree `source_sha256` is accepted: the launcher compares the recorded per-file hashes of the stage's own `*.py` files with the current files and prints `older-format receipt(s) ... accepted`.

## Copies out of the checkout and the paper-precision layer

**Writable copies.** The checkout is read-only (directories 0555, files 0444). Every copy of a package tree or file into a run location goes through `pipeline/writable_copy.py`: the copy takes the file contents but not the read-only modes, and the owner gets write access to every directory and file of the copy. This covers the paper copy of stage `A` (`rebuild.py`, `code/06_paper_assets/build_new_results.py`) and the manuscript copy of stage `L` (`pipeline/task.py`). `tests/paper_precision_and_copies` fails when shipped code calls a mode-preserving `shutil.copytree`, `copy2`, `copy`, `copymode` or `copystat` outside the two reviewed run-data copies. A leftover of a failed earlier attempt may sit in such a read-only directory: the aside step opens the directory of each file it moves, and stage `A` accepts an output directory that holds only the empty directory skeleton of that copy. Caches default to the build output (`MPLCONFIGDIR`, `TEXMFVAR` below `render/runtime`) when the caller sets none.

**Paper-precision layer.** After `compare_results.py` and `compare_paper_build.py`, the `comparison` stage runs `code/06_paper_assets/paper_precision.py`. It writes `paper_precision.json` and `paper_precision.txt` next to `comparison.json` and prints PASS or FAIL for four textual conditions: every number macro of the rebuilt paper exists in the stored macros with identical text; every table file that the paper inputs is byte-identical; every figure PDF the paper includes is identical after removing creation time, modification time and file ID (or has 0 changed pixels); and the rebuilt PDF has the same page count, no text difference and 0 changed pixels. FAIL lists the exact items. The layer is informational: it is never merged with the cell comparison verdict (see [TOLERANCES.md](../code/06_paper_assets/TOLERANCES.md)) and does not change the numerical comparison. The one-command monitor shows its result when it publishes the rebuilt PDF. It covers only what the paper prints; literal numerals typed in the LaTeX sources are the same source on both sides, and pixel identity cannot see a sub-pixel change. `code/06_paper_assets/comparison_known_classes.json` is a machine-readable classification that the layer reads for reporting only: identity columns that contain a run path, a draw counter that is blank in the stored file but filled in the rebuilt one, and registry text that names html or txt evidence. The layer counts how many cells outside their class tolerance fall in each class and how many fall in none.
