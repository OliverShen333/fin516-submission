# Integrated raw reproduction run

The integrated launcher submits the complete numerical task graph and the paper
build, and finishes with a comparison against the stored reference results.
The replication README gives the quick start; this file is the detailed reference.

## One command

From an immutable checkout of the integration release, with `RAW_ARCHIVES`
pointing at the directory containing the raw archives (see the replication
README for the layout), `NEW_RUN` naming a new scratch directory, and `FIN516_WHEELHOUSE` exported to the external verified
wheel directory:

```bash
python replication/pipeline/run.py --raw-root "$RAW_ARCHIVES" --run-root "$NEW_RUN" --max-running 8 --max-array-tasks 8 --prune
```

The launcher loads `anaconda3/2025.12` inside each Slurm allocation, bootstraps
the version-checked numerical stack and hash-pinned offline CPU torch wheels,
then uses that interpreter for every numerical child. It lets Slurm select QOS
unless `--qos` is explicitly supplied. The module's base packages remain part
of the recorded environment contract; the venv uses system site packages and
is not a portable container or independent proof of package isolation.

For a read-only plan, add `--dry-run`. No numerical work runs on the login node.
Arrays come from actual task lists and are split into groups of `--max-array-tasks`
tasks (default 8); a group is one Slurm array named `<stage>.<index>`. By default
(`--group-mode parallel`) a group waits only for the groups that hold tasks its own
tasks declare in `depends` and for the groups of the stages it depends on, so the
groups of one stage run side by side. `--group-mode chain` restores the old behavior
(each group waits for the previous group of its stage); `--chain-stages A,B` chains
only the named stages. Per-array concurrency (`%N`) is derived from
`--max-concurrent-jobs` (default 32) and `--max-concurrent-cpus` (default 80), see
"Concurrency caps" below; `--max-running N` is an optional extra ceiling per array.
A busy per-user submission limit (100 jobs, each array task counts) causes a visible
30-second wait before the next submission. Selection, freezing, chronological catalogue
construction and reducers are ordered explicitly. The launcher and task locks
prevent two processes from owning the same run/task outputs.

The generated `work/submission.json`, `work/job_index.json`, task JSON/Sbatch
files, task logs, successful receipts and failure reports identify every job.
Receipts bind task/configuration/protocol, lock, source and environment hashes,
upstream receipts and actual output bytes/hashes. A failed task has no success
receipt. `--resume` retains active jobs and matching outputs; changed production
source or protocol requires a fresh run. A smoke receipt is labeled explicitly
and cannot establish complete-paper acceptance.

## Registered order and ownership

The authoritative graph is [stages.json](stages.json), with command expansion in
[adapters.py](adapters.py) and [sensitivity_tasks.py](sensitivity_tasks.py).

1. launcher initializes writable parents, compatibility imports and the locked runtime.
2. data stage inventories 249 logical month/market inputs represented by 278 physical
   ZIPs, builds prices, raw daily counts, funding, RMS features, one chronological
   catalogue, outcomes, formation/continuous/event/signal features and K5/K1 lags.
   FE constructs dated fee tables from public versioned documentary inputs.
3. historical stage builds H4/v3 comparisons, H8 base/full driver fits, H9 rolling/expanding/LOO,
   and C's IC/composition/collinearity/convergence/event outputs.
4. model stage generates H13 selection/fits/evaluation, H16 lasso selection/path/core fits,
   H17 legacy network selection/fits, and M final architecture/frozen metadata,
   OLS/tree/network windows and reductions. Full windows own disjoint arrays.
5. general-model stage builds G, original H18, general23 and general MLP selection/windows, paired
   diagnostics and reductions, with original eight/four-thread fitting profiles.
6. trading stage builds development delay caches/fits, gross/net grids and calibration T;
   O generates 2026 prepared/lags/A/B signal/delay predictions and direct tables.
7. model stage owns the replacement-model predecessor. robustness stage owns S1 horizon/lead stability,
   Q1/Q2 referee task graphs and MD attribution tasks. The S1 A gate first
   computes its historical references from H4 and H8 predictions. MD computes
   both feature sets before comparing them. O-post waits for O, MD, S1 and C.
   O descriptive follows O-post. Q2 needs those predictions and tables, then
   runs the OLS group checks against the Q2 and MD results.
   Cumulative returns wait for O predictions. DS waits for H4 and O descriptive
   composition, which supplies its fresh 2026 counts/shares.
8. robustness stage S2 registers scale/leg/lead/block/label/ratio, slopes/role, event-definition,
   forward-fill, spot-fall recovery, tick and zero-share computations. Parent
   directories exist before import-time writers execute. Each native array
   retains its own index and historical thread profile.
9. Literal-claim checks validate empirical text assertions. L recomputes all
   ledger bindings from generated tables and the same protocol JSON. A rebuilds
   figures/tables and the PDF from source, PDF verifies its existence, and the
   comparison stage reports retained-reference differences. No production
   numerical adapter may substitute stored tables for a missing producer.

The shared method protocol contains 12 training months, a 3,600-second purge
and three-day monthly blocks. These are method inputs, not measured values.
The frozen v3 float32 comparison policy is unchanged; coefficients, point
metrics, counts, outcomes and printed-digit rules keep their existing policies.

## Measured costs and requests

CPU hours below are allocated hours where CPU allocation is known. Scan CPU
measurements use actual process CPU. Extrapolations are labeled and exclude
queue delay. Per-task memory requests are in `stages.json` or owner task lists.

| Stage | Measured evidence | Memory and disk evidence | Full-run implication |
|---|---|---|---|
| launcher environment | Offline bootstrap 36 s at 2 CPUs, about 0.020 allocated CPU h | 0.96 GiB RSS; temporary environment 825 MiB; external wheelhouse about 211 MB logical (273 MB allocated in launcher) | Rebuild once per empty run; version checks fail on drift |
| data stage D/DA | Thirteen months: prices 1,338.44 CPU s; raw counts 362.20 CPU s | Price process 1.36 GiB RSS | Raw-byte extrapolation: 4.41 CPU h prices and 1.195 CPU h counts |
| data stage E/F | Thirteen-month event/signal/lag batch 567 s, 554.885 CPU s | Batch peak 9.75 GiB; derived prefix 8.681 GB, observed data stage peak 9.248 GB | F requests 32 GiB/2 h; 83-month summaries request 64 GiB/2 h; full costs unmeasured |
| historical stage H4/H8/H9/C | Generated-window chain 396 s at 2 CPUs, about 0.220 allocated CPU h | Batch peak 3.06 GiB; retained historical stage evidence about 1.1 GiB | Full H4/H9/C request 2 CPUs/24 GiB/4 h; H8 24 GiB/3 h (first full run: H4/H8/H9 peaked at 10.7–12 GiB); full calendar unmeasured |
| model stage H13 | 2020 selection 153.20 s; one complete fit 1,295.74 s at 2 CPUs in owner calibration | Largest process 2.85 GiB RSS | Selection and per-window nodes request 2 CPUs/24 GiB/2 h; full 60-window cost unmeasured |
| model stage H16 | Selection 26.41 s; first path 15.40 s at 2 CPUs | About 1.3 GiB RSS | Paths/core fits/reductions separately scheduled; full core/aggregate unmeasured |
| model stage H17/M | Architecture 80.69–117.80 s; final tree 400.79 s; final NN 191.73 s; legacy NN 305.72 s, 4 CPUs | 1.2–1.8 GiB RSS; model stage retained 209 MiB | M window plus monthly evaluation 0.668 allocated CPU h; 60-window extrapolation 40.09 h, historical broader estimate 42.9033 h |
| general-model stage G | Thirteen new monthly tables about 103 s at 1 CPU | Up to 4.61 GiB batch RSS | Full feature volume and retained cache peak need measurement |
| general-model stage H18 | Original window 1,212 s at 8 CPUs; exact repeat 1,085 s | About 11.34 GiB batch RSS | 2.69 allocated CPU h/window; 161.6 h for 60 windows is an extrapolation |
| general-model stage general23 | One full fit/evaluation 3,362 s at 4 CPUs | About 9.82 GiB batch RSS | About 3.74 allocated CPU h/window; roughly 224 h for 60, excluding diagnostics |
| general-model stage general MLP | Selection 818 s; window 1,211 s; repeat 1,032 s, 4 CPUs | About 8.5–8.8 GiB batch RSS | Roughly 80.7 h for 60 measured-size windows plus selection; not a measured full run |
| trading stage T | Thirteen development caches + first delay fit/grid 207.45 s, 4 CPUs | About 1.22 GiB batch RSS | T tasks request 4 CPUs/16 GiB/12 h; full reductions unmeasured |
| trading stage O | January 2026 signal O23/T23/N23 585 s; A delay 245 s; B delay 223 s | Up to about 2 GiB batch RSS; trading stage retained 386 MiB | All 11 months and post/descriptive outputs remain unmeasured |
| robustness stage | Generated kernels/evaluators 2–14 s; January 2026 REF2 refits 54 s at 4 CPUs; referee reducers 2–41 s | 0.13–3.44 GiB RSS; retained robustness stage about 180.5 MB | Full MD/S1/S2 and sensitivity fits remain unmeasured; PLAN allowance 200–600 CPU h is uncertain |
| paper stage | Complete ledger about 10 s; 1.93 million-cell comparison 105 s; build 88 s at 1 CPU | Build about 245 MiB batch RSS; observed paper stage peak 1.37 GiB | These are stored-table costs, not independent raw-run evidence |

The measured stage receipts, scheduler accounting and disk samples of the
development smoke were kept outside this repository.

The integrated January-window smoke measured the following successful task
costs. Allocated CPU hours include initialization and hashing within each node;
RSS is the largest batch-process peak. Output MB are decimal bytes listed in
receipts, with overlap across stage roots; they are not additive disk peaks.
data stage's linked 8.681 GB handoff is excluded from these generated-stage rows.
All rows retain their outputs through comparison under the conservative prune
liveness policy. Full-calendar reducers absent from the window smoke remain
unmeasured.

| Smoke stage | Allocated CPU h | Actual CPU h | Peak RSS GiB | Receipt output MB |
|---|---:|---:|---:|---:|
| H4 | 0.1150 | 0.0900 | 2.517 | 390.115 |
| H8 | 0.0478 | 0.0334 | 1.985 | 33.628 |
| H9 | 0.0167 | 0.0118 | 1.883 | 35.228 |
| C | 0.0417 | 0.0323 | 2.206 | 25.995 |
| H13 | 0.8194 | 0.6976 | 2.748 | 46.983 |
| H16 | 0.0278 | 0.0154 | 1.243 | 0.494 |
| H17 | 0.6878 | 0.6246 | 1.673 | 5.695 |
| G, including padding | 0.1172 | 0.1007 | 2.932 | 1503.902 |
| H18 | 2.4533 | 2.1508 | 11.502 | 227.891 |
| M, including architecture selection | 1.2511 | 1.0311 | 1.588 | 148.264 |
| GM, including both selections and all window diagnostics/reducers | 8.3022 | 6.6393 | 10.125 | 357.276 |
| FE | 0.0011 | 0.0001 | 0.024 | 0.222 |
| T | 0.2389 | 0.2028 | 2.044 | 139.129 |
| Q1 | 0.0083 | 0.0031 | 1.935 | 11.093 |
| MD window | 0.0258 | 0.0243 | 1.270 | 0.050 |
| replacement pilot | 0.2278 | 0.2077 | 2.367 | 73.381 |

These are development smoke costs, with source changes recorded in diagnostic
receipts. Production runs require an immutable checkout. The public source tree
contains no wheel binaries; download and hash-check the external wheelhouse
before offline installation. Historical launcher merge commits retain wheel blobs,
which is why this repository publishes a clean source snapshot.

The completed smoke has 78 successful GM task receipts and no GM failures;
both aggregate acceptance files and all 46 generated table files passed
completeness checks. General/tree and neural predictions passed 147 and 263
owner checks, and 42 architecture/seed/stopping checks passed. All supported
window stages completed. The sampled downstream root peak was 4.277 GB,
excluding the data stage linked inputs; the final run-parent footprint was 5.687 GB,
including reference snapshot, replay builds, wheelhouse and extra environment
checks. Those are diagnostic footprints, not full-run peak estimates.

## Disk and pruning

Raw archives remain read-only. The measured thirteen-month data stage data tree is
8.681 GB, including 4.523 GB paired prices and 2.108 GB RMS outputs. A flat
83-month extrapolation is about 55.4 GB before model/general/sensitivity caches.
The initial live quota check of the development smoke had only about 33.8 GiB below the soft scratch
limit; later checks had about 30.2 GiB. After owner-managed cleanup, a later
check had 65.7 GiB (about 70.5 GB) free. This covers the prefix projection but
does not cover the complete model and sensitivity graph.

Historical 85 GB model/event caches and 8.8 GB general-feature estimates are
planning evidence, not measured new-run upper bounds. Event-definition outputs
add seven separately fitted definitions. robustness stage's conservative 300 GiB escalation
threshold is not permission to allocate that space from the present quota.
Use an initial full-run planning allowance of 200 GB free, including the
55.4 GB prefix projection, historical 85 GB model/event and 8.8 GB general
allowances, and about 50 GB contingency. This is a starting allowance, not a
measured peak bound. Relative to the 70.5 GB free check, it requires about
130 GB additional space. The owner will release verified-backed-up data on
request. Report the additional GB required immediately when the run projection
exceeds available headroom; do not wait for a disk-full failure. Reassess before
the seven event-definition branches, whose combined peak remains unmeasured.

The current graph needs prices/features through G, DS, trading, raw tick audits
and event/forward-fill sensitivity. Deleting them after F would break consumers.
Pruning must wait for the final registered consumer and preserve receipt hashes
and deletion records; it must never traverse input links or delete another
package's run root. A post-consumer prune cannot remove the projected 55.4 GB prefix peak
that occurs before those consumers finish. The development smoke completed launcher's `--prune`: a final
Slurm task after successful comparison verifies each recorded generated-data
file against its receipt before deletion, keeps symlinked input files untouched,
and retains all results, logs and receipts with `work/prune.json`. The conservative
last-consumer boundary is final comparison because tools read shared roots.
Pruned runs cannot be resumed; use a fresh run. This terminal cleanup reduces
retained disk only, with no promised reduction to the production peak. A full run needs
sufficient extra scratch space or a separately validated streaming-storage plan. No full-run storage claim is made from the small smoke.

## Acceptance procedure

1. Record the approved integration commit, clone it into a dedicated workspace, and
   verify a clean tree. Do not reuse another run's environment or derived data.
2. Establish the PLAN's enforced filesystem isolation and tracing. Expose only
   source/protocol/fee inputs, raw ZIPs read-only, module runtime and new writable
   roots; deny private/old-derived roots and bundled measured results to numerical
   children. Test deliberate forbidden reads. Environment variables alone are
   insufficient. Use fresh HOME/cache/temp directories within the new run.
3. On a network-enabled host with Python 3.13, download the locked official
   wheels using `pipeline/download_wheelhouse.py --wheelhouse EXTERNAL_DIRECTORY`;
   export `FIN516_WHEELHOUSE` and transfer the verified directory if needed.
   Compute nodes lack outbound networking; installation itself is offline.
   Run the package/static/unit gates in Slurm; record the live quota/QOS and
   ensure storage can accommodate the prefix projection plus model and sensitivity caches.
   Obtain the initial 200 GB free allowance from the owner before the full run;
   monitor and request further space explicitly as stage measurements improve.
4. Execute the one command above inside that controlled context. Preserve every
   submission/task/job/failure/receipt and runtime access trace. Missing outputs,
   unauthorized paths, checksum drift, changed source or failed claims stop
   acceptance; do not replace them with bundled values.
5. After completion, archive `sacct` state/CPU/RSS, actual per-stage/peak disk,
   raw checksums, environment receipts, all result comparisons, ledger source
   audit, claim checks and PDF comparisons. Comparison alone may read the
   immutable delivered results/PDF. Report every stage that did not run or did
   not pass, including extra/missing output-schema differences.

The bounded integration smoke command uses the explicit data stage-generated input tree
and `--smoke --input-data GENERATED_DATA`. It runs the full production-sized
January 2021 model window, with 2020 training, plus February price padding for G.
It cannot supply 2025 training or 2026 evaluation. O, Q2, full-calendar stability,
sensitivity, DS and raw-ledger/paper closure therefore remain distinct full-run
gates; stored replay proves rendering identity only.

## Launcher dependency handling and receipt hashing

- Every dependency is decided by one function (`resolve_dependency`) for each producer node, in this order: (a) the job is live in `squeue` (PENDING, RUNNING, SUSPENDED, COMPLETING, CONFIGURING and similar): keep `afterok`; (b) otherwise, if every task receipt of that node exists, carries the current numerical hash of its stage and (for a node submitted in this launch, including a `--rerun-stages` node) was written by the job the launcher submitted, the dependency is satisfied and `afterok` is dropped, even when Slurm has purged the job (MinJobAge); a node reused from an earlier launch is accepted by the resume rules; (c) otherwise, if `sacct` reports FAILED, CANCELLED, TIMEOUT, OUT_OF_MEMORY or NODE_FAIL, the launcher stops and names the node, job and state; (d) otherwise (unknown job, missing or mismatching receipts) it stops with a message naming the node. The stale-stage set decides only whether an OLD receipt may be reused; a receipt written in this launch by the submitted job is always valid. Receipts are verified for the one node, never for the whole stage.
- Receipts carry `array_job_id` (SLURM_ARRAY_JOB_ID) next to `job_id`, because every task of a job array has its own `SLURM_JOB_ID`.
- The decision repeats on every pass of the submit-budget wait loop, so a long throttle cannot leave a purged dependency in the command.
- Source binding is described in the next section (it replaces the earlier whole-tree production-source hash).

## Leftovers of failed tasks are set aside before a retry

A task that fails after it wrote some files has no receipt, and exclusive writers (atomic parquet, month records
such as `checks/inputs_slopes_<month>.json`, step logs `work/logs/models_<stage>/<step>_*`) stop with FileExistsError
when the retry finds them. `pipeline/aside.py` moves such files out of the way automatically; it never deletes.

- When: the launcher does it for every task it is about to submit without a valid receipt, before `sbatch`
  (a dry run only reports it, as an `aside` key on the plan line; the key is absent when nothing is found); the task
  wrapper does it again at the start of a task that ran before (failure record or wrapper log present), after the
  task lock was taken, so a race cannot leave leftovers.
- What: every file below the task's declared `outputs` (or `parents`; narrowed to the payload month and market),
  atomic-write staging names included, and the step logs of its `final23_models/pipeline.py --step N` command,
  that no valid receipt lists. Files go to `<run root>/aside/<UTC time>/<task label>/<path relative to the run root>`;
  `<UTC time>/<task label>.manifest.json` lists task, reason, who moved them (launcher or task, job id), path,
  size, sha256 and the new location of every file.
- Never moved: a file listed by any valid receipt (of any task or stage), a symbolic link, run bookkeeping
  (receipts, failures, task files, task locks, job index, environment, aside folders), a file older than the init
  receipt, and a file that a live neighbour may own (another task whose declared paths and month cover it and whose
  task lock is held or whose Slurm job is RUNNING): it is reported as deferred and stays.
- Refused (launch stops, or a dry run warns; nothing moved for that task): an unreadable receipt, or an unreceipted
  file below the declared output of a task of another stage that has a valid receipt.
- Locks: a task takes its task lock first and then the run-wide `work/aside.lock`; the mover holds the aside lock
  while it probes the other task locks and moves, so two tasks (or the launcher and a task) never move each other's
  live files. `python pipeline/aside.py --run-root R [--apply]` lists (or moves) the leftovers of every task without a receipt.
- The guard `Receipt output changed` and every other integrity check are unchanged. The launcher hashes files up to 1 GiB
  on the login node (larger files are moved and listed without a hash).

## Every directory a task writes into is declared or created

A task creates only what the launcher or the task wrapper made for it: the `parents` of its stage
(`pipeline/stages.json`), the child directories `tables`, `parts`, `checks`, `qc`, `report`, `logs`,
`monthly` and `predictions` below every S1 and S2 parent, and, for Q1, Q2 and MD, the directories of
`code/05_sensitivity/tasks.py:initialize`. A writer must not assume a directory that was created by hand: for example `sensitivity.compute` writes below
`data/derived/signal_dataset_v1/wf_v32_sensitivity`, which the stage declares.

`pipeline/path_preflight.py` reads the scripts of every task with the `ast` module (nothing is run), follows
module constants, f-strings, `Path` joins, `.parent`, small helper functions, loops over listed directories,
`from module import name`, and the options and root replacements of the stages that run without a task list
(claims, L, A, comparison, and the paper build). For every write (`to_parquet`, `to_csv`, `write_text`,
`open(..., 'w')`, `np.save`, `savefig`, `shutil` and `os` copies and renames, symlinks) it checks that the
directory exists when the task starts. It does if it is declared (or an ancestor of a declared directory, or a
wrapper child directory), or the task's own scripts make it, or an earlier task of the plan makes it. A name that
the code computes at run time never proves that a specifically named directory exists.

The launcher runs the check after planning, for the stages that still have pending nodes. A real launch refuses
before any `sbatch` with the file, line, path and the sentence "add the directory to the stage parents in
pipeline/stages.json"; a dry run prints `path-preflight: WARNING a real launch would refuse` and continues.
`pipeline/static_gate.py` runs the same check on the whole graph, so a new undeclared write fails the gate, and
it compares the tables inside `path_preflight.py` with `pipeline/task.py` (wrapper stages, child directories,
stages that skip parents, the commands of the stages without a task list) and checks that every ledger input is
produced by a stage that stage L waits for.
`python pipeline/path_preflight.py [--stages S2,A] [--json out.json] [--all]` lists the result by hand.

Declaring a parent also makes the launcher create it, makes every later task of the stage list its files in its
receipt, and lets the leftover rule move unreceipted files of a failed task from it. A script's own
`mkdir` counts as creating a directory for this check, so a writer that creates a directory of its own should be
declared as well; the check cannot tell a declared directory from a created one in that case, and the report lists
such directories separately.

Reads are checked only as a report (`pipeline/path_preflight.py` function `reads_report`): each read path must
be written by an earlier task of the plan, lie below a declared parent of an earlier stage, or exist in the run.

## Every import resolves to the file its author meant

A task runs `python <package>/<script>`. Python puts the script directory first on `sys.path`, and most scripts then insert the package root in front of it (their header loads `config`). A module of a family that does `from pipeline import X` therefore gets the repository package `pipeline/` and not the family file `pipeline.py` next to it.

`pipeline/import_resolution.py` reproduces the import resolution of every script the package runs, without running anything: the path set by the wrapper and by the script header (insertions, appends, the research layout of `source_map.json` as `config.prepare_layout` builds it), every top-level import of every module that the script loads (module level in execution order, function bodies afterwards, a module cached in `sys.modules` stays cached), and the file the author meant (the file named by the importing module's own path insertion, else its sibling, else the package root). A finding is `conflict` (resolved file differs from the intended one), `ambiguous` (several local files carry the name, path order decides), `unresolved` (the name exists in the package but is not on the path of this script) or `shadows_stdlib`.

* The static gate fails on any finding that is not listed, with a reason, in `pipeline/import_resolution_reviewed.json`; a listed entry that no longer matches a finding also fails (a stale list would hide the next collision).
* The launcher runs the same check for the scripts of the pending stages after the path preflight and refuses before any `sbatch` (a dry run prints `import-preflight: WARNING ...` and continues).
* The two failing families now have unique entry module names (`event_def_sens/event_def_pipeline.py`, `ffill_entry/ffill_pipeline.py`); `source_map.json` keeps the private names as keys, so the research layout still offers the old file names.
* A script that needs `figstyle` must not look for it below the layout's `paper/` (that directory is the writable run directory and holds no shipped file): `04_trading/cumret/compute.py` imports it from `code/06_paper_assets/figures`.

## Receipt outputs and source binding

Receipt outputs. Tasks of one stage run at once under a shared parent directory, so a
receipt lists only files that belong to its task and are final (`pipeline/receipt_outputs.py`).
Atomic-write staging names are never listed: `.name.pid.uuid.tmp`, `.name.random.partial`,
`.name.random.tmp`, `.name.tmp`, `name.ext.tmp`, `name.tmp.pid`, `name.ext.part` and the
`..._stage_<uuid>` directory. A task whose payload names a month (D, DA, E_features,
E_outcomes) lists only the files of that month (and market) below its declared parent, and
fails if it produced none. A task with declared outputs lists exactly those. Any other task
lists its parent directory without staging names and skips a file that changes while it is
being read (a sibling is still writing it). Prerequisite verification is strict: every real
output must exist and match a hash recorded by one of the prerequisite receipts (a shared file
that a later task rewrote has several recorded versions); each file is hashed once.
Staging entries in older receipts are ignored, a missing or changed final output stops the task.

Source binding. A receipt records two source hashes. The numerical hash covers one stage: the
roots listed for it in `pipeline/numerical_scopes.json` (the stage's own code directories and
files plus the shared roots `config.py`, `pipeline/protocol.py`, `pipeline/protocol.json`,
`pipeline/model_kernel.py`). The scopes are checked by `tests/receipts_and_source_binding`: the import and path-literal
closure of every stage must stay inside its roots, so adding an import to a stage requires adding
its root. The infrastructure hash covers every other `*.py` file (`pipeline/*.py` such as
`task.py`, the launcher and the adapters, `tests/`) and `pipeline/*.json` other than the protocol.
The protocol and lock hashes stay strict for the whole run. An infrastructure change never rejects a
receipt; it is recorded in the receipt and in `work/source_change_log.json`. Receipts written by
earlier releases (whole-tree `source_sha256`) are accepted: for them the launcher compares the old
per-file hashes of the stage's own `*.py` files with the current files and prints a log line
`older-format receipt(s) ... accepted`.

Resume after a fix. On `--resume` the launcher compares every completed receipt of a selected stage
with the current numerical hash of that stage. A drift stops the launch and names the stage, its
changed files and the downstream stages, unless
- `--rerun-stages A,B` marks A, B and everything downstream stale: they are submitted again, the rest
  keeps its receipts; or
- `--adopt-source-change --source-change-reason "..."` accepts the new numerical hash for the drifted
  stages that are not rebuilt (old hash, new hash, changed files, reason and user go to
  `work/source_change_log.json`; the adoption is remembered for later launches).
The launcher deletes nothing and cancels nothing: old receipts and outputs stay until a new task
replaces them, and a stale stage that still has an active job stops the launch. A rerun starts the
owner scripts over existing outputs; writers that refuse to overwrite (exclusive create, for example
`fee_inputs.py`, the convergence and general23/gmlp23 writers, `final23_models/pipeline.py` logs)
fail loudly until the operator has moved that stage's old outputs aside.

## Resource requests and release-relink on resume

Resources are scheduling data. `stages.json` and the task builders' resource records are outside every
numerical scope, so changing a request never changes a stage's numerical hash and never makes a stage
stale. Full-calendar measurements of the first full run (peak RSS from Slurm accounting, which can include
page cache and then sits at the request) raised the following requests: memory 24 GiB for H4, H8, H9, H13,
C, H16 and replacement (split tasks inherit the stage request); R 8 GiB, DA 4 GiB, E_features 16 GiB.
Time limits of stages that are unmeasured at full scale: H17 and M 3 h; Q1, Q2, MD, S1, S2, O_post and
O_descriptive 4 h; cumret 2 h. The per-task time of Q1, Q2, MD, S1 and S2 now comes from the stage's
`time` (`pipeline/stage_resources.py`). A job that was already submitted keeps its old request; raise a
pending job with `scontrol update JobId=<id> MinMemoryNode=<MB> TimeLimit=<HH:MM:SS>`.

Per-node dependency check. A dependency job that Slurm no longer lists and that accounting reports
COMPLETED is dropped only after the receipts of the node that job belongs to (from `job_index.json`) are
verified. The other nodes of the same stage are never checked as a whole; each is covered by its own job
id, which keeps `afterok` while that job is PENDING, RUNNING, SUSPENDED or COMPLETING. A missing or
mismatching receipt of a dropped node stops the launcher and names the node.

Relink and live jobs. The launcher refuses to refresh the research_layout links while any job of this
run (listed in `job_index.json`) is live, because a running job of the previous release still imports
through the old links. The message names the jobs; wait for them or cancel only those, then resume. The
launcher never cancels jobs. `--dry-run` only prints a warning.

Release-relink. `init` creates absolute links under `work/research_layout` into the release checkout of
that moment. On `--resume` from a different checkout the launcher (`pipeline/layout_links.py`) compares
every link with the expected target in the current checkout (`source_map.json`) and, when they differ,
verifies first that each new target exists and that every numerical file below it is byte-identical to the
file below the old target; when the old checkout is no longer readable, the new file is compared with the
hash recorded in the run's receipts, and a numerical file without a recorded hash is listed as unverified.
Any difference refuses the launch with the list and changes nothing. Otherwise each link is replaced
atomically, the full old/new list is written to `work/layout_relink_<time>.json`, and a `layout_relinked`
event goes to `work/source_change_log.json`. `--dry-run --resume` only reports. Relative links were
rejected: the layout (under the run root) and the checkout (wherever it is unpacked) have no stable
relative position, so a moved checkout would break them as well.

## Concurrency caps and group chunking

Chunking. The first launch that plans a stage records its group size in every
`work/job_index.json` entry (`chunk`, `throttle`) and in `work/submission.json`
(`chunk_size`, `throttle`, `group_mode`). On `--resume`, every stage that already has a
job-index entry keeps that size (`chunk_source: recorded`), so group names, receipts and
the active-job reuse check stay valid. Entries written before this change have no `chunk`
and are read with `--legacy-chunk-size` (default 8, the old default); the launcher checks
that the regrouped task counts equal the recorded ones and stops otherwise. A new
`--max-array-tasks` applies only to stages with no job-index entry (`chunk_source: new`).
A group cannot exceed 100 tasks (the per-user submit limit).

Independence rule. Tasks are grouped by dependency level exactly as before. A group
depends on the groups that contain the tasks named in its tasks' `depends` lists (the
owner task lists), plus every group of each stage listed in `stages.json` `depends`.
Tasks without a declared edge are independent, because they already ran concurrently
inside one array. Selection, freeze, per-window fit before evaluation, merge/reduction,
catalogue and every `phase()` ordering of the owner lists are declared edges, so they stay
ordered; singleton stages are one group.

Throttle derivation. Two arrays can run together only if neither depends (directly or
through other arrays) on the other, so the arrays running at one time form an antichain of
the group graph. For a new array with n tasks of c CPUs the launcher computes
`%N = max(1, min(n, floor(J*n/Sj), floor(C*n/Sc)))` where J and C are the caps
(`--max-concurrent-jobs`, `--max-concurrent-cpus`) minus what incomparable arrays that are
already active in Slurm can still use (their recorded `throttle`, 8 for old entries; arrays
of an old chain count once), and Sj and Sc bound the total tasks and CPUs of any set of
incomparable arrays that includes this one: n plus, for each chain of a greedy chain cover
of the group graph, the largest incomparable member of that chain. Every array in an
antichain therefore receives a share of its own bound, and the shares add up to at most the
cap (the floor of one task per array is the only possible excess). A task of 4 CPUs counts 4
against the CPU cap. Slurm itself still enforces the QOS limits, so these values only shape
fairness; groups that cannot start yet remain pending, and sbatch rejections for the per-user
submit limit are waited out as before.


### Resuming after a task list changes

For a never-started stage whose cancelled jobs used a different task count,
explicitly name the stage in `--resume --rerun-stages`. The launcher retains
the recorded chunk size. Active stale jobs or existing receipts with an
incompatible chunk layout still prevent this change. The launcher does not
cancel jobs or remove files. Check for partial outputs before any retry.

A legacy singleton for F, H4, H8, H9, C, T or O can still be verified using
its original command and calendar. Review numerical drift before using
`--adopt-source-change` with a documented reason. A live task continues
to run its original checkout. Keep that checkout immutable until it finishes.
Use separate immutable checkouts for each release.

## Copies out of the immutable checkout, and the informational paper-precision layer

**Writable copies.** The release checkout is read-only (directories 0555, files 0444). Every copy of a package
tree or file into a run location goes through `pipeline/writable_copy.py`: the copy takes the file contents but
not the read-only modes, and the owner gets write access to every directory and file of the copy. This covers
the paper copy of stage A (`rebuild.py`, `code/06_paper_assets/build_new_results.py`) and the manuscript copy of
stage L (`pipeline/task.py`). `tests/paper_precision_and_copies` fails when shipped code calls a mode-preserving `shutil.copytree`,
`copy2`, `copy`, `copymode` or `copystat` outside the two reviewed run-data copies. A leftover from a failed
earlier attempt may sit in such a read-only directory: the aside step opens up the directory of each file it moves,
and stage A accepts an output directory that holds only the (empty) directory skeleton of that failed copy.
The checkout permissions and the immutable-source rule are not changed. Caches default to the build output
(`MPLCONFIGDIR`, `TEXMFVAR` below `render/runtime`) when the caller sets none.

**Paper-precision layer (informational).** After `compare_results.py` and `compare_paper_build.py`, the comparison
stage runs `code/06_paper_assets/paper_precision.py`. It writes `paper_precision.json` and `paper_precision.txt` next to
`comparison.json` and prints PASS or FAIL for four textual conditions: every number macro of the rebuilt paper exists
in the delivered macros with identical text; every table file that the paper inputs is byte-identical; every figure
PDF the paper includes is identical after removing creation time, modification time and file ID (or has 0 changed
pixels); the rebuilt PDF has the same page count, no text difference and 0 changed pixels. FAIL lists the exact items.
It is informational: it is never merged with the tolerance policies (see
`code/06_paper_assets/TOLERANCE_POLICY.md`), does not alter `compare_results.py`, and always exits 0 so that it
cannot fail the stage. It covers only what the paper prints; literal numerals typed in the LaTeX sources are the same
source on both sides, and pixel identity cannot see a sub-pixel change.
`code/06_paper_assets/comparison_known_classes.json` is a machine-readable classification that the layer reads
for reporting only: identity columns that contain a run path, a draw counter blank in the delivered file but filled in
the rebuilt one, and registry text that names html or txt evidence. The layer counts how many policy-v3 failures fall
in each class and how many fall in none; it changes no outcome.
