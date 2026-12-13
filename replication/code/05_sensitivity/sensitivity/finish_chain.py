"""Run finish.py, closeout.py and ratio_robust/finalize.py as one all-or-nothing step (Slurm).

finish.py rewrites label_composition.csv and label_catchup.csv (paper-window P1, legacy window kept as P1_legacy2020),
source_sets.csv, baseline_reconciliation.csv and code_manifest.csv in place; ratio_robust/finalize.py then compares
its own tables with the rewritten label_catchup.csv. The rewritten files are listed by receipts of earlier tasks
with their earlier content, so a failure after the rewrite would leave files that no receipt describes and the
launcher would refuse every later resume. Before anything is rewritten this script keeps a copy of those files;
if any of the three steps fails, the copies are put back byte for byte and the failing exit status is returned.
ratio_robust/finalize.py writes ratio_robust.csv, r_quantiles.csv, the reconciliation and the ordering table in this step.
A copy left by a killed process is put back first on the next start; after a finished or restored attempt the copy is removed."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
from pathlib import Path
import filecmp, os, shutil, subprocess, sys
OUT = Path(_fin_config.resolve('repo', '')) / 'results/2026-12-06_sensitivity'
T = OUT / 'tables'
BACKUP = Path(_fin_config.resolve('data', 'derived/signal_dataset_v1/wf_v32_sensitivity')) / 'finish_backup'
REWRITTEN = ['label_composition.csv', 'label_catchup.csv', 'source_sets.csv', 'baseline_reconciliation.csv', 'code_manifest.csv']
HERE = Path(__file__).resolve().parent
STEPS = [HERE / 'finish.py', HERE / 'closeout.py', HERE.parent / 'ratio_robust' / 'finalize.py']


def restore():
    for name in REWRITTEN:
        if not filecmp.cmp(BACKUP / name, T / name, shallow=False):
            shutil.copyfile(BACKUP / name, T / name)


def main():
    assert os.environ.get('SLURM_JOB_ID'), 'Slurm required'
    if BACKUP.is_dir():
        restore()  # a previous attempt died without restoring: start again from the saved state
    else:
        BACKUP.mkdir()
        for name in REWRITTEN:
            shutil.copyfile(T / name, BACKUP / name)
    for step in STEPS:
        print('STEP', step.name, flush=True)
        result = subprocess.run([sys.executable, str(step)], env=dict(os.environ))
        if result.returncode:
            restore()
            shutil.rmtree(BACKUP)
            print('RESTORED', ' '.join(REWRITTEN), flush=True)
            raise SystemExit(f'{step.name} exited {result.returncode}')
    shutil.rmtree(BACKUP)  # the copies are only for a failed or killed attempt; a later re-run of the stage must not restore them
    print('DONE', flush=True)


if __name__ == '__main__':
    main()
