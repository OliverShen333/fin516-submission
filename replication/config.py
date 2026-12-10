"""Single configuration for the copied replication sources.

Export the variables in config.example.env before launching Python or Slurm.
The compatibility tree contains links to package copies, never original code.
"""
from pathlib import Path
import json
import os
import sys

PACKAGE_DIR = Path(__file__).resolve().parent
WORK_DIR = Path(os.environ.get('FIN516_WORK_DIR', str(PACKAGE_DIR / '_work'))).expanduser().resolve()
DATA_DIR = Path(os.environ.get('FIN516_DATA_DIR', str(WORK_DIR / 'data'))).expanduser().resolve()
RESULTS_DIR = Path(os.environ.get('FIN516_RESULTS_DIR', str(PACKAGE_DIR / 'stored_results'))).expanduser().resolve()
PAPER_DIR = Path(os.environ.get('FIN516_PAPER_DIR', str(PACKAGE_DIR / 'paper'))).expanduser().resolve()
PYTHON = os.environ.get('FIN516_PYTHON', sys.executable)
REPO_DIR = WORK_DIR / 'research_layout'


def _link(destination, source):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_symlink():
        if destination.resolve() != source.resolve():
            raise RuntimeError('Configuration changed; choose a fresh FIN516_WORK_DIR: ' + str(destination))
    elif not destination.exists():
        destination.symlink_to(source, target_is_directory=source.is_dir())


def prepare_layout():
    """Expose original relative import paths using only the copied sources."""
    _link(REPO_DIR / 'results', RESULTS_DIR)
    _link(REPO_DIR / 'paper', PAPER_DIR)
    mapping = json.loads((PACKAGE_DIR / 'source_map.json').read_text())
    for original, copied in mapping.items():
        if original.startswith('code/') or original.startswith('legacy/'):
            _link(REPO_DIR / original, PACKAGE_DIR / copied)
    for directory in [REPO_DIR / 'legacy/scripts', PACKAGE_DIR / 'code/01_data/legacy',
                      PACKAGE_DIR / 'code/02_events/legacy']:
        if str(directory) not in sys.path:
            sys.path.append(str(directory))


def resolve(kind, suffix=''):
    """Resolve a formerly personal path without retaining account names."""
    roots = {'repo': REPO_DIR, 'data': DATA_DIR, 'legacy': REPO_DIR / 'legacy',
             'user': Path.home()}
    if kind == 'python':
        return PYTHON
    return str(roots[kind] / suffix)


prepare_layout()
