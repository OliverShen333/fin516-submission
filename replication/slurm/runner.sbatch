#!/usr/bin/env bash
#SBATCH --job-name=fin516-%x
#SBATCH --partition=@PARTITION@
#SBATCH --qos=@QOS@
@ACCOUNT_DIRECTIVE@
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=@CPUS@
#SBATCH --mem=@MEM@
#SBATCH --time=@TIME@
#SBATCH --output=@LOG_DIR@/%x-%j.out
#SBATCH --error=@LOG_DIR@/%x-%j.err
set -eo pipefail
set +u
module purge
module load "${FIN516_PYTHON_MODULE:-anaconda3/2025.12}"
set -u
export FIN516_PACKAGE_DIR="@PACKAGE_DIR@"
export FIN516_TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"
if [ -n "${FIN516_TASKS_FILE:-}" ]; then
  export FIN516_TASK_JSON="$(python -c 'import json,os; tasks=json.load(open(os.environ["FIN516_TASKS_FILE"])); print(json.dumps(tasks[int(os.environ["FIN516_TASK_ID"])]))')"
fi
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
/usr/bin/time -v bash -c @COMMAND@
