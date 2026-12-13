#!/usr/bin/env bash
# One command from a blank environment to the whole paper.
#   bash replication/run_all.sh --workdir /path/to/large/disk/fin516
# Options: --workdir DIR --raw-root DIR --run-root DIR --dry-run --download-only
#          --skip-download --detach --status --from-stage NAME [-- launcher args]
# Settings (module, partition, limits) come from environment variables; see
# replication/config.example.env. A config file is read from --config FILE,
# $FIN516_CONFIG or <workdir>/config.env; variables already set in the environment win.
set -eo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Find --workdir and --config without consuming the arguments.
workdir="${FIN516_WORKDIR:-}"; config="${FIN516_CONFIG:-}"; args=("$@"); keep=()
for ((i = 0; i < ${#args[@]}; i++)); do
  case "${args[i]}" in
    --) keep+=("${args[@]:i}"); break ;;
    --workdir) workdir="${args[i+1]:-}"; keep+=("${args[i]}") ;;
    --workdir=*) workdir="${args[i]#--workdir=}"; keep+=("${args[i]}") ;;
    --config) config="${args[i+1]:-}"; i=$((i + 1)) ;;
    --config=*) config="${args[i]#--config=}" ;;
    *) keep+=("${args[i]}") ;;
  esac
done
[ -n "$config" ] || { [ -n "$workdir" ] && [ -f "$workdir/config.env" ] && config="$workdir/config.env"; } || true

if [ -n "$config" ]; then
  [ -f "$config" ] || { echo "Config file not found: $config" >&2; exit 2; }
  saved="$(export -p | grep -E '^declare -x FIN516_' || true)"
  # shellcheck disable=SC1090
  source "$config"
  eval "$saved"
  # Hand-run paths in the example file are not used here; run_all derives them from the work directory.
  unset FIN516_PACKAGE_DIR FIN516_RUN_ROOT FIN516_RAW_DIR FIN516_WORK_DIR FIN516_DATA_DIR \
        FIN516_RESULTS_DIR FIN516_PAPER_DIR FIN516_WHEELHOUSE
fi

: "${FIN516_PYTHON_MODULE=anaconda3/2025.12}"
: "${FIN516_PYTHON:=python3}"
export FIN516_PYTHON_MODULE FIN516_PYTHON

# Load the module system when this is a non-interactive shell.
if ! type module >/dev/null 2>&1; then
  for init in "${MODULESHOME:-/usr/share/Modules}/init/bash" /usr/share/Modules/init/bash /etc/profile.d/modules.sh; do
    # shellcheck disable=SC1090
    [ -f "$init" ] && { source "$init"; break; }
  done
fi
if type module >/dev/null 2>&1 && [ -n "$FIN516_PYTHON_MODULE" ]; then
  module purge
  module load "$FIN516_PYTHON_MODULE" || { echo "Module $FIN516_PYTHON_MODULE could not be loaded. Set FIN516_PYTHON_MODULE to a module that exists (module avail)." >&2; exit 2; }
elif [ -n "$FIN516_PYTHON_MODULE" ]; then
  echo "Note: no module command found; using $FIN516_PYTHON as is." >&2
fi
command -v "$FIN516_PYTHON" >/dev/null || { echo "Python not found: $FIN516_PYTHON" >&2; exit 2; }
exec "$FIN516_PYTHON" "$HERE/run_all.py" "${keep[@]}"
