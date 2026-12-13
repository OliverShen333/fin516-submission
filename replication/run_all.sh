#!/usr/bin/env bash
set -eo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
workdir="${FIN516_WORKDIR:-}"; config="${FIN516_CONFIG:-}"; args=("$@"); keep=()
read_only=
for ((i = 0; i < ${#args[@]}; i++)); do
    case "${args[i]}" in
        --) keep+=("${args[@]:i}"); break ;;
        -h|--help) exec python3 "$HERE/run_all.py" --help ;;
        --status) read_only=1; keep+=("${args[i]}") ;;
        --workdir) workdir="${args[i+1]:-}"; keep+=("${args[i]}") ;;
        --workdir=*) workdir="${args[i]#--workdir=}"; keep+=("${args[i]}") ;;
        --config)
            config="${args[i+1]:?--config requires a file}"
            i=$((i + 1))
            ;;
        --config=*) config="${args[i]#--config=}" ;;
        *) keep+=("${args[i]}") ;;
    esac
done
if [[ -z "$config" && -n "$workdir" && -f "$workdir/config.env" ]]; then
    config="$workdir/config.env"
fi
if [[ -n "$config" ]]; then
    [[ -f "$config" ]] || { echo "Config file not found: $config" >&2; exit 2; }
    saved="$(export -p | grep -E '^declare -x FIN516_' || true)"
    source "$config"
    eval "$saved"
fi
if [[ -n "$read_only" ]]; then
    exec python3 "$HERE/run_all.py" "${keep[@]}"
fi
if [[ -v FIN516_PYTHON && ! -v FIN516_PYTHON_MODULE ]]; then
    export FIN516_PYTHON_MODULE=
fi
source "$HERE/slurm/runtime.sh"
fin516_load_modules
export FIN516_PYTHON="${FIN516_PYTHON:-python3}"
command -v "$FIN516_PYTHON" >/dev/null || { echo "Python not found: $FIN516_PYTHON" >&2; exit 2; }
exec "$FIN516_PYTHON" "$HERE/run_all.py" "${keep[@]}"
