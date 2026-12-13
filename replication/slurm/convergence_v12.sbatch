#!/usr/bin/env bash
# Allocation copied from code/convergence_v12/run.sbatch
# Runtime limits are recorded requests, not measured execution times.
#SBATCH --partition=@PARTITION@
#SBATCH --qos=@QOS@
@ACCOUNT_DIRECTIVE@
#SBATCH --job-name=repl-convergence_v12
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=5G
#SBATCH --time=00:30:00
#SBATCH --output=repl-%x-%A_%a.out
#SBATCH --error=repl-%x-%A_%a.err
set -eo pipefail
module purge
if [ -n "${FIN516_PYTHON_MODULE:-}" ]; then module load "$FIN516_PYTHON_MODULE"; fi
set -u
: "${FIN516_PACKAGE_DIR:?Source replication/config.example.env first}"
PYTHON="${FIN516_PYTHON:-python3}"
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}" OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}" NUMEXPR_NUM_THREADS=1 MLP_THREADS="${SLURM_CPUS_PER_TASK:-1}"
LAYOUT="$($PYTHON -c 'import sys; sys.path.insert(0,sys.argv[1]); import config; print(config.REPO_DIR)' "$FIN516_PACKAGE_DIR")"
cd "$LAYOUT/code/convergence_v12"
"$PYTHON" -u "$@"
