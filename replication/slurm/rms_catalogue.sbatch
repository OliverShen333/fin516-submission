#!/usr/bin/env bash
# Executable allocation source: legacy/sbatch/slurm/stage2_rms_catalogue.sbatch
# Allocation copied from code/final23_models/run.sbatch
# Runtime limits are recorded requests, not measured execution times.
#SBATCH --partition=@PARTITION@
#SBATCH --qos=@QOS@
@ACCOUNT_DIRECTIVE@
#SBATCH --job-name=repl-rms_catalogue
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=${FIN516_WORK_DIR:-.}/logs/%x-%A.out
#SBATCH --error=${FIN516_WORK_DIR:-.}/logs/%x-%A.err
set -eo pipefail
module purge
if [ -n "${FIN516_PYTHON_MODULE:-}" ]; then module load "$FIN516_PYTHON_MODULE"; fi
set -u
: "${FIN516_PACKAGE_DIR:?Source replication/config.example.env first}"
PYTHON="${FIN516_PYTHON:-python3}"
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}" OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}" NUMEXPR_NUM_THREADS=1 MLP_THREADS="${SLURM_CPUS_PER_TASK:-1}"
LAYOUT="$($PYTHON -c 'import sys; sys.path.insert(0,sys.argv[1]); import config; print(config.REPO_DIR)' "$FIN516_PACKAGE_DIR")"
cd "$LAYOUT/legacy/scripts"
"$PYTHON" -u "$@"
