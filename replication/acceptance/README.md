# Blank-environment acceptance harness

Independent acceptance tooling for the raw-archive reproduction. It does not
modify the release under test; it wraps how the release is executed.

| File | Purpose |
|---|---|
| `blank_run.sh` | `preflight` (hash check, static grep), `dry-run`, `launch [--resume]` of the one-command pipeline with a minimal environment |
| `job_wrapper.sh` | Runs one payload inside a bubblewrap sandbox, traced by `strace -f`, checked by the allowlist |
| `bin/sbatch` | sbatch shim: rewrites each job script's payload line to go through `job_wrapper.sh`; Slurm options are unchanged |
| `path_allowlist.py` | Classifies every traced file access (stdlib only); self-test via `python3 path_allowlist.py selftest` |
| `sandbox_selftest.sh`, `sandbox_probe.py`, `verify_selftest.py` | Deliberate forbidden reads/writes inside the sandbox; checks they fail and are caught |
| `disk_watch.sh`, `watch_run.sh` | Quota sampling with a 40 GiB free-space stop flag; job/failure/allowlist monitor |

## Sandbox contents

Read-only: system `/usr` (and `/etc` entries needed for libraries, fonts, TeX), the release tree,
the raw archive directory and the pinned virtual environment. Read-write: the run root, plus a fresh HOME
and TMPDIR inside the run root. The network, IPC, PID and UTS namespaces are unshared and the
root is remounted read-only. Absent: the home directory, all other scratch trees, the private
repository, integration/work/run trees, and old derived data.
Inside the release, production jobs additionally see empty overlays instead of `stored_results/`,
`replication/paper/{ledger,tables,figures}`, `paper/build/`, the frozen CI macros, and the
numeric reference JSON files. Only the `comparison` stage is run without those overlays.
The launcher runs in the same sandbox (network kept for Slurm RPC, munge socket bound).

## Usage

```bash
export ACCEPT_BASE=<scratch directory>/acceptance   # working directory; holds release<TAG>_commit.txt, release<TAG>_sha256.txt and venv
export ACCEPT_RAW=/path/to/raw                  # raw archives
export ACCEPT_RELEASE=$ACCEPT_BASE/release      # read-only checkout under test
export ACCEPT_RUN=$ACCEPT_BASE/run              # new run root
python3 -m venv "$ACCEPT_BASE/venv"
"$ACCEPT_BASE/venv/bin/python" -m pip install -r replication/requirements.txt
replication/acceptance/blank_run.sh preflight   # hashes, static grep, disk
replication/acceptance/blank_run.sh dry-run     # sandboxed launcher dry run
replication/acceptance/blank_run.sh launch      # add --resume to continue
```

`ACCEPT_VENV`, `ACCEPT_HARNESS`, `ACCEPT_DENY` and `ACCEPT_TAG` are optional overrides. Before a launch, submit `sandbox_selftest.sh` (arguments are listed at its top) and check the result with `verify_selftest.py`. `watch_run.sh BASE` and `disk_watch.sh HARNESS RUN` monitor jobs and quota. The harness needs `bwrap` and `strace` on the compute nodes.

## Allowlist semantics

A successful read or execute must be under an allowed read root, a successful write under the
run root. Any attempt, successful or not, at a sensitive prefix or at a denied baseline path is a
violation (listing the empty overlay directory itself is recorded, not a violation). A violation
or a lost trace makes the job exit 97, so dependent jobs never start. Relative paths whose
working directory cannot be determined are reported as `WARN` and reviewed manually.
Evidence is written outside the run root to `harness/evidence/jobs/<stage>.<job>_<task>.*`.

## Known limits

The bwrap/strace wrapper runs outside the sandbox (it is the harness, not the release) and
reads only its own files. Slurm and `module` initialisation also run outside the sandbox before the
payload starts. Compute-node isolation relies on bubblewrap user namespaces, not on a separate account.

## Allowlist categories

* listing the empty overlay of a denied directory is recorded (`denied-dir-listed-empty`); anything below it is a violation;
* stat-only probes of a denied file are recorded (`denied-file-stat-only`); open, read or execute are violations;
* the launcher may stat link targets of previous release checkouts (`stat-only-previous-release`);
* failed write attempts on the read-only `/usr` tree are counted (`write-attempt-system-readonly`); writes elsewhere are violations.
