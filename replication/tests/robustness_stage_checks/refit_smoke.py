"""Compare explicit REF2 monthly refits using historical development inputs.

Supply a writable FIN516_DATA_DIR with development-only input links created by
the caller; reference-derived inputs are never used in a production run.
"""
import importlib.util
import os
from pathlib import Path
import sys

assert os.environ.get('SLURM_JOB_ID'), 'Slurm required'
Path(os.environ['FIN516_RESULTS_DIR']).mkdir(parents=True, exist_ok=True)
package = Path(__file__).resolve().parents[2]
directory = package / 'code/05_sensitivity/referee_pkg2'
sys.path.insert(0, str(directory))
spec = importlib.util.spec_from_file_location('legacy', directory / 'legacy.py')
legacy = importlib.util.module_from_spec(spec)
sys.modules['legacy'] = legacy
spec.loader.exec_module(legacy)
(legacy.RESULT / 'tables').mkdir(parents=True, exist_ok=True)
failures = []
for mode, group in [('lead','spot_dominant'), ('panel','all'), ('horizon','all')]:
    legacy.fit('2025-01', mode, group)
    try:
        legacy.check('2025-01', mode, group)
    except AssertionError as error:
        failures.append(mode)
        print('FAIL', mode, str(error), flush=True)
    else:
        print('PASS', mode, group, flush=True)
assert not failures, failures
