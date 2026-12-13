"""Run historical-window acceptance from newly generated upstream stage outputs.

FIN516_DATA_DIR (or --input-data) identifies data stage's input data root. All new historical-stage
outputs are written under --run-root. An optional explicit historical root is
read only by the final comparison subprocess, after production has finished.
"""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time

PACKAGE = Path(__file__).resolve().parents[2]


def input_paths(month):
    calendar = [f'{year}-{m:02d}' for year in range(2020, 2026) for m in range(1, 13)]
    if month not in calendar[12:]:
        raise ValueError('Validation month must be in 2021-01 through 2025-12')
    k = calendar.index(month)
    months = calendar[k-12:k+1]
    paths = []
    for value in months:
        base = Path('derived/signal_dataset_v1')
        paths.append(base / ('lockbox_2025' if value.startswith('2025') else 'dev') / f'{value}.parquet')
        paths.extend(base / folder / f'{value}.parquet' for folder in ['lags_v3', 'lags_v4/K5', 'lags_v4/K1'])
        paths.append(base / 'lags_v4/qc' / f'{value}.json')
    return months, paths


def inventory(source, paths):
    """Reject missing inputs and links escaping the upstream producer's run."""
    rows, missing = [], []
    for relative in paths:
        path = source / relative
        if not path.is_file():
            missing.append(str(relative))
            continue
        canonical = path.resolve()
        if not canonical.is_relative_to(source):
            raise ValueError(f'Upstream input resolves outside supplied producer root: {path} -> {canonical}')
        hasher = hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b''):
                hasher.update(block)
        rows.append(dict(relative=str(relative), canonical=str(canonical), bytes=path.stat().st_size, sha256=hasher.hexdigest()))
    if missing:
        raise FileNotFoundError('Incomplete data stage training-window delivery; missing inputs:\n' + '\n'.join(missing))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-data', type=Path, default=os.environ.get('FIN516_DATA_DIR'))
    parser.add_argument('--run-root', type=Path, required=True)
    parser.add_argument('--month', default='2021-01')
    parser.add_argument('--reference-data', type=Path, help='Explicit comparison-only signal_dataset_v1 root')
    parser.add_argument('--preflight-only', action='store_true', help='Check presence and containment; do not hash or run numerical work')
    parser.add_argument('--verify-only', action='store_true', help='Under Slurm, rehash data stage inputs and compare them to the recorded input inventory')
    args = parser.parse_args()
    if args.input_data is None:
        parser.error('Set FIN516_DATA_DIR or pass --input-data for generated data stage inputs')
    source = args.input_data.expanduser().resolve()
    output = args.run_root.expanduser().resolve()
    months, paths = input_paths(args.month)
    if output == source or output.is_relative_to(source):
        raise ValueError('historical stage acceptance run root must be outside the data stage input root')
    if args.preflight_only:
        missing = [str(path) for path in paths if not (source/path).is_file()]
        escaped = [str(path) for path in paths if (source/path).is_file() and not (source/path).resolve().is_relative_to(source)]
        print(json.dumps(dict(months=months, input_root=str(source), missing=missing, escaped=escaped), indent=2))
        raise SystemExit(int(bool(missing or escaped)))
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('Hashing inputs and numerical acceptance require a Slurm allocation')
    if args.verify_only:
        manifest = output/'work/window_provenance.json'
        provenance = json.loads(manifest.read_text())
        if inventory(source, paths) != provenance['input_inventory']:
            raise AssertionError('data stage inputs changed after the recorded window inventory')
        provenance['inputs_unchanged_after_run'] = True
        provenance['input_verification_job_id'] = os.environ['SLURM_JOB_ID']
        manifest.write_text(json.dumps(provenance, indent=2))
        print('All 65 data stage input hashes remain unchanged')
        return
    for name in ['data', 'work', 'results', 'paper']:
        if (output/name).exists():
            raise FileExistsError(f'Choose a fresh historical stage acceptance root: {output/name}')
    rows = inventory(source, paths)
    for name in ['data', 'work', 'results', 'paper', 'logs']:
        (output/name).mkdir(parents=True, exist_ok=True)
    for relative in paths:
        target = output/'data'/relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.symlink_to(source/relative)
    env = os.environ.copy()
    env.update(FIN516_DATA_DIR=str(output/'data'), FIN516_WORK_DIR=str(output/'work'),
               FIN516_RESULTS_DIR=str(output/'results'), FIN516_PAPER_DIR=str(output/'paper'),
               FIN516_MODE='rerun', FIN516_TARGET_END_MONTH=args.month,
               OPENBLAS_NUM_THREADS='2', OMP_NUM_THREADS='2', MKL_NUM_THREADS='2',
               PYTHONNOUSERSITE='1')
    for key in ['WF_OUT', 'WF_MONTHS', 'WF_SUMMARY', 'WF_DIRS', 'WF_LAYERS', 'WF_PARITY', 'LAGS_OUT', 'LAGS_DIR', 'FIN516_TASK_JSON', 'FIN516_MONTHS',
                'V9_HORIZONS', 'V9_MODE', 'V9_STAGE', 'V9_PERIOD_PART', 'V9_OLD_K5', 'COLLIN_HORIZONS', 'COLLIN_DIAG', 'COLLIN_RESULT']:
        env.pop(key, None)
    provenance = dict(kind='generated-input window check', month=args.month, target_end_month=args.month, training_months=months[:-1],
                      source_root=str(source), input_inventory=rows, slurm_job_id=os.environ['SLURM_JOB_ID'], stages=[])
    provenance['environment'] = dict(python=sys.version, executable=sys.executable,
        packages={name: importlib.metadata.version(name) for name in ['numpy', 'pandas', 'scipy', 'pyarrow', 'scikit-learn']},
        threads={name: env[name] for name in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS']})
    manifest = output/'work/window_provenance.json'
    manifest.write_text(json.dumps(provenance, indent=2))
    for stage in ['H4', 'H8', 'H9', 'C']:
        started = time.monotonic()
        argv = [sys.executable, str(PACKAGE/'code/driver_v8/pipeline.py'), '--stage', stage, '--smoke', '--months', args.month]
        with (output/'logs'/f'{stage}.log').open('w') as log:
            result = subprocess.run(['/usr/bin/time', '-v', '-o', str(output/'logs'/f'{stage}.time'), *argv], env=env, stdout=log, stderr=subprocess.STDOUT)
        provenance['stages'].append(dict(stage=stage, returncode=result.returncode, wall_s=time.monotonic()-started))
        manifest.write_text(json.dumps(provenance, indent=2))
        if result.returncode:
            raise RuntimeError(f'{stage} failed; see {output/"logs"/(stage+".log")}')
    if args.reference_data:
        subprocess.run([sys.executable, str(PACKAGE/'tests/window_pipeline/compare_window.py'), '--new', str(output/'data/derived/signal_dataset_v1'),
                        '--reference', str(args.reference_data.resolve()), '--month', args.month,
                        '--target-end-month', args.month,
                        '--output', str(output/'work/window_comparison.json')], env=env, check=True)
    provenance['completed'] = True
    provenance['comparison_performed'] = bool(args.reference_data)
    manifest.write_text(json.dumps(provenance, indent=2))
    print('historical stage pipeline-input window completed:', output)


if __name__ == '__main__':
    main()
