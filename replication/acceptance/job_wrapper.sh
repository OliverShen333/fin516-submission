#!/usr/bin/env bash
# Run one numerical job payload inside a bubblewrap filesystem sandbox, traced
# with strace and checked against the runtime path allowlist.
#   job_wrapper.sh STAGE -- COMMAND...
# Required environment (set by blank_run.sh and carried by sbatch --export=ALL):
#   FIN516_RUN_ROOT FIN516_PACKAGE_DIR FIN516_RAW_DIR FIN516_RUNTIME_ROOT
#   FIN516_ACCEPT_DENY_FILE  (an unreadable, empty file outside every bound path)
# Optional: FIN516_ACCEPT_KEEP_TRACE=1 keeps the raw strace file.
set -uo pipefail
STAGE="$1"; shift
[ "$1" = "--" ] && shift
[ "$STAGE" = launcher ] && set -- /usr/bin/time -v "$@"
ACC="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUN="$(readlink -f "$FIN516_RUN_ROOT")"
REL="$(readlink -f "$FIN516_PACKAGE_DIR/..")"
RAW="$(readlink -f "$FIN516_RAW_DIR")"
WHEEL="$(readlink -f "${FIN516_RUNTIME_ROOT:-${FIN516_WHEELHOUSE:-/nonexistent}}")"
TAG="${STAGE}.${SLURM_JOB_ID:-$(date +%s)}_${SLURM_ARRAY_TASK_ID:-0}"
HARNESS="$(readlink -f "${FIN516_ACCEPT_HARNESS:-$RUN/..}")"
EVID="$HARNESS/evidence/jobs"
if [ "$STAGE" = launcher ]; then BASE="$HARNESS"; else BASE="$RUN"; fi
HOMEDIR="$BASE/sandbox/home"
TMPD="$BASE/sandbox/tmp/$TAG"
mkdir -p "$EVID" "$HOMEDIR" "$TMPD"
[ "$STAGE" = launcher ] || mkdir -p "$RUN/work/logs"

# Denied baseline paths, unless this is the final comparison stage.
DENY_ARGS=()
if [ "$STAGE" != "comparison" ]; then
  while IFS=$'\t' read -r kind path; do
    if [ "$kind" = dir ]; then DENY_ARGS+=(--tmpfs "$path"); else DENY_ARGS+=(--ro-bind "$FIN516_ACCEPT_DENY_FILE" "$path"); fi
  done < <(/usr/bin/python3 "$ACC/path_allowlist.py" denies --release "$REL")
fi

# Sanitised PATH: only system and module runtime directories.
CLEAN_PATH=""
IFS=: read -ra PARTS <<< "$PATH"
for d in "${PARTS[@]}"; do
  case "$d" in
    /usr/*|/bin|/sbin) CLEAN_PATH="${CLEAN_PATH:+$CLEAN_PATH:}$d";;
    "$ACC/bin") if [ "$STAGE" = launcher ]; then CLEAN_PATH="${CLEAN_PATH:+$CLEAN_PATH:}$d"; fi;;
  esac
done

ENVARGS=(--setenv PATH "$CLEAN_PATH" --setenv HOME "$HOMEDIR" --setenv TMPDIR "$TMPD"
         --setenv XDG_CACHE_HOME "$HOMEDIR/.cache" --setenv XDG_CONFIG_HOME "$HOMEDIR/.config"
         --setenv MPLCONFIGDIR "$HOMEDIR/mpl" --setenv PIP_CACHE_DIR "$HOMEDIR/pip"
         --setenv NUMBA_CACHE_DIR "$HOMEDIR/numba" --setenv TEXMFVAR "$HOMEDIR/texmf-var"
         --setenv TEXMFHOME "$HOMEDIR/texmf" --setenv TEXMFCONFIG "$HOMEDIR/texmf-config"
         --setenv PYTHONNOUSERSITE 1 --setenv PYTHONDONTWRITEBYTECODE 1
         --setenv LANG "${LANG:-C.UTF-8}" --setenv USER "${USER:-user}")
while IFS='=' read -r k v; do
  case "$k" in
    FIN516_*|SLURM_*|OMP_*|OPENBLAS_*|MKL_*|NUMEXPR_*|LD_LIBRARY_PATH|CONDA_*|SSL_CERT_FILE|LC_ALL|TZ)
      ENVARGS+=(--setenv "$k" "$v");;
  esac
done < <(env)

ETC=()
for f in ld.so.cache ld.so.conf ld.so.conf.d passwd group nsswitch.conf localtime alternatives fonts texmf texlive \
         ssl pki crypto-policies ghostscript ImageMagick-6 mime.types protocols services hosts host.conf; do
  [ -e "/etc/$f" ] && ETC+=(--ro-bind "/etc/$f" "/etc/$f")
done
VARS=()
for d in /var/lib/texmf /var/lib/texlive /var/cache/fontconfig; do [ -e "$d" ] && VARS+=(--ro-bind "$d" "$d"); done

EXTRA_W=(); CWD_IN="$RUN/work"
if [ "$STAGE" = launcher ]; then
  # The launcher only submits jobs: it keeps the network namespace (Slurm RPC) and the munge socket.
  UNSH=(--unshare-user --unshare-pid --unshare-ipc --unshare-uts)
  ETC=(--ro-bind /etc /etc); VARS=()
  LAUNCH=(--ro-bind /run/munge /run/munge --symlink ../run /var/run --ro-bind "$ACC" "$ACC" --bind "$HARNESS" "$HARNESS")
  EXTRA_W=(--extra-write "$HARNESS" --extra-read "$ACC"); for r in "$(dirname "$REL")"/release*; do [ "$r" != "$REL" ] && EXTRA_W+=(--stat-only "$r"); done; CWD_IN="$HARNESS"
else
  UNSH=(--unshare-all); LAUNCH=()
fi
BW=(/usr/bin/bwrap --die-with-parent "${UNSH[@]}" --clearenv
    --ro-bind /usr /usr --symlink usr/bin /bin --symlink usr/sbin /sbin --symlink usr/lib /lib --symlink usr/lib64 /lib64
    "${ETC[@]}" "${VARS[@]}"
    --proc /proc --dev /dev --ro-bind /sys /sys --tmpfs /tmp
    --ro-bind "$REL" "$REL" --ro-bind "$RAW" "$RAW" "${LAUNCH[@]}")
mkdir -p "$RUN"
BW+=(--bind "$RUN" "$RUN")
[ -d "$WHEEL" ] && BW+=(--ro-bind "$WHEEL" "$WHEEL")
BW+=("${DENY_ARGS[@]}" --remount-ro / "${ENVARGS[@]}" --chdir "$CWD_IN")

TRACE_FIFO="$TMPD/trace.fifo"; rm -f "$TRACE_FIFO"; mkfifo "$TRACE_FIFO"
OUT="$EVID/$TAG.allowlist.json.gz"
if [ "${FIN516_ACCEPT_KEEP_TRACE:-0}" = 1 ]; then
  /usr/bin/python3 -c '
import sys
src,dst=sys.argv[1:3]
with open(src) as a, open(dst,"w") as b:
    for l in a: b.write(l)
' "$TRACE_FIFO" "$EVID/$TAG.trace" &
  # keep-trace mode: also run the checker on the stored file afterwards
  KEEP=1
else
  /usr/bin/python3 "$ACC/path_allowlist.py" stream --fifo "$TRACE_FIFO" --out "$OUT" \
      --release "$REL" --raw "$RAW" --run "$RUN" --wheelhouse "$WHEEL" --stage "$STAGE" --cwd "$CWD_IN" "${EXTRA_W[@]}" > "$EVID/$TAG.checker.out" 2>&1 &
  KEEP=0
fi
CHECKER=$!

START=$(date +%s)
/usr/bin/strace -f --seccomp-bpf -qq -y -s 8192 -e trace=%file,fork,vfork,clone,clone3 -o "$TRACE_FIFO" -- "${BW[@]}" -- "$@"
RC=$?
wait "$CHECKER"; CRC=$?
if [ "$KEEP" = 1 ]; then
  /usr/bin/python3 "$ACC/path_allowlist.py" check --trace "$EVID/$TAG.trace" --out "$OUT" \
      --release "$REL" --raw "$RAW" --run "$RUN" --wheelhouse "$WHEEL" --stage "$STAGE" --cwd "$CWD_IN" "${EXTRA_W[@]}" > "$EVID/$TAG.checker.out" 2>&1
  CRC=$?
fi
END=$(date +%s)
printf '{"tag":"%s","stage":"%s","job":"%s","payload_exit":%s,"allowlist_exit":%s,"wall_s":%s,"host":"%s"}\n' \
  "$TAG" "$STAGE" "${SLURM_JOB_ID:-0}" "$RC" "$CRC" "$((END-START))" "$(hostname)" > "$EVID/$TAG.json"
rm -f "$TRACE_FIFO"; rm -rf "$TMPD"
if [ "$RC" -ne 0 ]; then exit "$RC"; fi
if [ "$CRC" -ne 0 ]; then echo "ACCEPTANCE FAILURE: path allowlist violated or trace lost for $TAG; see $OUT" >&2; exit 97; fi
exit 0
