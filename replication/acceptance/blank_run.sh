#!/usr/bin/env bash
# Blank-environment acceptance run. Run on the login node.
# Required environment: ACCEPT_BASE (working directory), ACCEPT_RAW (raw archives). See README.md.
#   blank_run.sh preflight        verify release, virtual environment, static grep, disk
#   blank_run.sh dry-run          sandboxed launcher dry-run (no submission)
#   blank_run.sh launch [--resume] [extra run.py args]
# The launcher itself runs inside the bubblewrap sandbox (job_wrapper.sh launcher);
# every Slurm job is rewritten by bin/sbatch to run inside the same sandbox.
set -euo pipefail
ACC="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE="${ACCEPT_BASE:?set ACCEPT_BASE to the acceptance working directory}"
RELEASE="${ACCEPT_RELEASE:-$BASE/release}"
RUN="${ACCEPT_RUN:-$BASE/run}"
VENV="${ACCEPT_VENV:-$BASE/venv}"
RAW="${ACCEPT_RAW:?set ACCEPT_RAW to the directory holding the raw archives}"
HARNESS="${ACCEPT_HARNESS:-$BASE/harness}"
DENY="${ACCEPT_DENY:-$BASE/deny/unreadable}"
MODE="${1:-preflight}"; [ $# -gt 0 ] && shift || true
mkdir -p "$HARNESS/evidence" "$HARNESS/home-login" "$(dirname "$DENY")"
[ -e "$DENY" ] || { : > "$DENY"; chmod 000 "$DENY"; }

preflight() {
  echo "== release commit: $(cat "$BASE/release${ACCEPT_TAG:-}_commit.txt")"
  (cd "$RELEASE" && sha256sum -c --quiet "$BASE/release${ACCEPT_TAG:-}_sha256.txt") && echo "release hashes ok ($(wc -l < "$BASE/release${ACCEPT_TAG:-}_sha256.txt") files)"
  [ -z "$(find "$RELEASE" -type f -perm /222 | head -1)" ] && echo "release is read-only"
  echo "== static personal-path grep"
  { grep -rInF -e "$HOME" -e "$USER" "$RELEASE" || true; } > "$HARNESS/evidence/static_grep_personal.txt"
  { grep -rIlP '[\x{4e00}-\x{9fff}]' "$RELEASE" || true; } > "$HARNESS/evidence/static_grep_cjk.txt"
  echo "personal-path lines: $(wc -l < "$HARNESS/evidence/static_grep_personal.txt"); files with CJK: $(wc -l < "$HARNESS/evidence/static_grep_cjk.txt")"
  echo "== raw archive inventory"
  (cd "$RAW" && find . -type f | wc -l; du -sh .) | tee "$HARNESS/evidence/raw_inventory_summary.txt"
  (cd "$RAW" && find . -type l | head -3)
  echo "== quota"; checkquota | sed -n 3,4p
  echo "== shared Python"; "$VENV/bin/python" "$RELEASE/replication/pipeline/environment_smoke.py" --versions-only
}

launcher_env() {
  # Match the launcher and compute environments to the prepared shared Python.
  env -i HOME="$HARNESS/home-login" USER="$USER" LANG=C.UTF-8 PATH=/usr/bin:/bin \
      ACCEPT_ACC="$ACC" ACCEPT_RELEASE="$RELEASE" ACCEPT_RUN="$RUN" ACCEPT_RAW="$RAW" ACCEPT_VENV="$VENV" ACCEPT_HARNESS="$HARNESS" ACCEPT_DENY="$DENY" \
      bash -c '
set -eo pipefail
set -u
export PATH="$ACCEPT_ACC/bin:$PATH"
export FIN516_RUNTIME_ROOT="$ACCEPT_VENV" FIN516_VENV_PYTHON="$ACCEPT_VENV/bin/python" FIN516_ACCEPT_DENY_FILE="$ACCEPT_DENY" FIN516_ACCEPT_HARNESS="$ACCEPT_HARNESS"
export FIN516_RUN_ROOT="$ACCEPT_RUN" FIN516_PACKAGE_DIR="$ACCEPT_RELEASE/replication" FIN516_RAW_DIR="$ACCEPT_RAW"
unset PYTHONPATH PYTHONHOME || true
exec "$ACCEPT_ACC/job_wrapper.sh" launcher -- "$FIN516_VENV_PYTHON" "$ACCEPT_RELEASE/replication/pipeline/run.py" "$@"
' bash "$@"
}

case "$MODE" in
  preflight) preflight ;;
  dry-run)
    launcher_env --raw-root "$RAW" --run-root "$RUN" --max-running 8 --max-array-tasks 8 --prune --dry-run "$@" ;;
  custom)
    launcher_env --raw-root "$RAW" --run-root "$RUN" "$@" ;;
  launch)
    [ -e "$HARNESS/STOP_LOW_DISK" ] && { echo "low-disk stop flag present"; exit 2; }
    nohup setsid bash "$ACC/disk_watch.sh" "$HARNESS" "$RUN" 300 40 > "$HARNESS/disk_watch.log" 2>&1 &
    echo $! > "$HARNESS/disk_watch.pid"
    launcher_env --raw-root "$RAW" --run-root "$RUN" --max-array-tasks "${ACCEPT_MAXARR:-8}" ${ACCEPT_MAXRUN:+--max-running $ACCEPT_MAXRUN} --prune "$@" ;;
  *) echo "unknown mode $MODE"; exit 2 ;;
esac
