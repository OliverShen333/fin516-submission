#!/usr/bin/env bash
#SBATCH --job-name=fin516-%x
#SBATCH --partition=@PARTITION@
#SBATCH --qos=@QOS@
@ACCOUNT_DIRECTIVE@
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=@CPUS@
#SBATCH --mem=@MEM@
#SBATCH --time=@TIME@
set -eo pipefail
export FIN516_PACKAGE_DIR=@PACKAGE_DIR@
source "$FIN516_PACKAGE_DIR/slurm/runtime.sh"
fin516_load_modules
export FIN516_TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"
if [[ -n "${FIN516_TASKS_FILE:-}" ]]; then
    export FIN516_TASK_JSON
    FIN516_TASK_JSON="$("${FIN516_BOOTSTRAP_PYTHON:-python3}" -c 'import json,os; tasks=json.load(open(os.environ["FIN516_TASKS_FILE"])); print(json.dumps(tasks[int(os.environ["FIN516_TASK_ID"])]))')"
fi
export PYTHONUTF8=1
export LC_ALL="${FIN516_LOCALE:-C.UTF-8}"
if ! [[ "$(locale charmap)" = UTF-8 ]]; then
    echo "Set FIN516_LOCALE to an installed UTF-8 locale." >&2
    exit 2
fi
export XDG_CACHE_HOME="$FIN516_WORK_DIR/cache"
export NUMBA_CACHE_DIR="$XDG_CACHE_HOME/numba"
export MPLCONFIGDIR="$XDG_CACHE_HOME/matplotlib"
export PIP_CACHE_DIR="$XDG_CACHE_HOME/pip"
export TMPDIR="${FIN516_TMP_DIR:-${SLURM_TMPDIR:-$FIN516_WORK_DIR/tmp}}"
export JOBLIB_TEMP_FOLDER="$TMPDIR"
mkdir -p "$NUMBA_CACHE_DIR" "$MPLCONFIGDIR" "$PIP_CACHE_DIR" "$TMPDIR"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
/usr/bin/time -v bash -c @COMMAND@
