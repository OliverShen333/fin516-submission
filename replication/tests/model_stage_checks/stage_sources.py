"""Prepare a development calibration copy; never a blank-run acceptance fixture.

The supplied reference data is read only. This explicitly reuses F/H9 inputs to
isolate model parity while raw-stage owners build their independent adapters.
Selection metadata and model predictions are computed afresh in the run root.
"""
import argparse
import json
import shutil
from pathlib import Path


def stage(package, run, upstream):
    source = run / 'source'
    shutil.copytree(package, source, ignore=shutil.ignore_patterns(
        'stored_results', 'paper', '_work', '__pycache__', '*.pyc'))
    mapping = json.loads((source / 'source_map.json').read_text())
    for name in ('models_v13', 'lasso_v16', 'mlp_v17'):
        for path in (source / 'code/03_features_models' / name).glob('*.py'):
            mapping[f'code/{name}/{path.name}'] = str(path.relative_to(source))
    (source / 'source_map.json').write_text(json.dumps(mapping, indent=2))
    root = run / 'data/derived/signal_dataset_v1'
    months = [f'2020-{m:02d}' for m in range(1, 13)] + ['2021-01']
    for month in months:
        for relative in (f'dev/{month}.parquet', f'lags_v4/K5/{month}.parquet'):
            target = root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.symlink_to((upstream / relative).resolve())
    for path in (upstream / 'wf_v9_K5S_roll/tasks').glob('2021-01_*'):
        target = root / 'wf_v9_K5S_roll/tasks' / path.name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.symlink_to(path.resolve())
    (run / 'calibration_provenance.json').write_text(json.dumps({
        'scope': 'model calibration from historical F/H9; not raw or blank proof',
        'upstream': str(upstream.resolve()), 'months': months,
        'selection_metadata_copied': False, 'predictions_copied': False,
    }, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-root', type=Path, required=True)
    parser.add_argument('--upstream-data', type=Path, required=True)
    args = parser.parse_args()
    stage(Path(__file__).resolve().parents[2], args.run_root, args.upstream_data)
