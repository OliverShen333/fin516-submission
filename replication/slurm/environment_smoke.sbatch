#!/usr/bin/env bash
#SBATCH --job-name=fin516-env-smoke
#SBATCH --partition=all
#SBATCH --qos=test
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:15:00
#SBATCH --output=fin516-env-%j.out
#SBATCH --error=fin516-env-%j.err
set -eo pipefail
set +u
module purge
module load anaconda3/2025.12
set -u
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export FIN516_WORK_DIR="${FIN516_WORK_DIR:?Set an isolated writable output directory}"
ROOT="${SLURM_SUBMIT_DIR:?}"
RUN="$FIN516_WORK_DIR"
python "$ROOT/replication/pipeline/verify_wheelhouse.py"
/usr/bin/time -v python -m venv --system-site-packages "$RUN/venv"
/usr/bin/time -v "$RUN/venv/bin/python" -m pip install --no-index --find-links "$ROOT/replication/wheelhouse" --require-hashes -r "$ROOT/replication/torch.lock"
FIN516_WORK_DIR="$RUN" "$RUN/venv/bin/python" "$ROOT/replication/pipeline/environment_smoke.py"
