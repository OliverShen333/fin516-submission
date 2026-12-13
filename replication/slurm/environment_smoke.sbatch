#!/usr/bin/env bash
#SBATCH --job-name=fin516-env-smoke
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:15:00
#SBATCH --output=fin516-env-%j.out
#SBATCH --error=fin516-env-%j.err
set -eo pipefail
export FIN516_WORK_DIR="${FIN516_WORK_DIR:?Set an isolated writable output directory}"
cd "${SLURM_SUBMIT_DIR:?}/replication"
source slurm/runtime.sh
fin516_load_modules
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export TMPDIR="$FIN516_WORK_DIR/tmp"
mkdir -p "$TMPDIR"
"${FIN516_PYTHON:-python3}" -c 'from pipeline.task import environment; environment()'
