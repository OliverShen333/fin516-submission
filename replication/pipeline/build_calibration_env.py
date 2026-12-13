"""Build the shared CPU torch calibration environment inside a Slurm job.

This recipe is evidence gathering, not a final environment lock. Start from
module purge; module load anaconda3/2025.12 and invoke with --env-dir PATH.
The original recorded torch build is tried first. The CPU index's nearest stable
compatible version is used only if that exact wheel cannot be downloaded.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--env-dir', type=Path, required=True)
    parser.add_argument('--dns-overrides', type=Path,
                        help='Optional hostname/IP map resolved on a host with DNS; retain TLS hostname checks')
    parser.add_argument('--offline', action='store_true',
                        help='Install exact recorded torch from a previously staged official wheelhouse')
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):
        parser.error('Environment creation and import checks must run through Slurm')
    if sys.version_info[:3] != (3, 13, 9):
        parser.error('This calibration recipe requires Python 3.13.9 from the documented module')
    root = args.env_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    if (root/'ENV_RECEIPT.md').exists():
        raise FileExistsError('Completed shared environment already exists; reuse its receipt')
    wheels = root/'wheelhouse'
    wheels.mkdir(exist_ok=True)
    logs = root/'logs'/('job-'+os.environ['SLURM_JOB_ID'])
    logs.mkdir(parents=True, exist_ok=True)
    start = time.time()
    env = dict(os.environ, PYTHONNOUSERSITE='1', PIP_DISABLE_PIP_VERSION_CHECK='1',
               PIP_CACHE_DIR=str(root/'pip-cache'))

    def run(name, command, required=True):
        result = subprocess.run(command, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        (logs/(name+'.log')).write_text(result.stdout)
        print(name, 'exit', result.returncode, flush=True)
        if result.returncode and required:
            raise RuntimeError(name + ' failed; see ' + str(logs/(name+'.log')))
        return result

    run('venv', [sys.executable, '-m', 'venv', '--system-site-packages', str(root)])
    python = str(root/'bin/python')
    pip = [python, '-m', 'pip']
    if args.dns_overrides:
        mapping = json.loads(args.dns_overrides.read_text())
        (root/'dns-overrides.json').write_text(json.dumps(mapping, indent=2))
        # Connect to the supplied IP while urllib3 retains the original server
        # name for SNI and certificate verification. No trust check is disabled.
        wrapper = ("import socket,sys,runpy,json; original=socket.getaddrinfo; "
                   "mapping=json.loads(sys.argv.pop(1)); "
                   "socket.getaddrinfo=lambda host,*a,**k: original(mapping.get(host,host),*a,**k); "
                   "sys.argv[0]='pip'; runpy.run_module('pip',run_name='__main__')")
        pip = [python, '-c', wrapper, json.dumps(mapping)]
    index = 'https://download.pytorch.org/whl/cpu'
    requested = '2.15.0+cpu'
    original = (subprocess.CompletedProcess([], 0) if args.offline else
                run('original-wheel', pip+['download', '--no-deps', '--index-url', index,
                                          '--dest', str(wheels), 'torch=='+requested], False))
    if args.offline:
        if not list(wheels.glob('torch-2.15.0+cpu-*.whl')):
            raise FileNotFoundError('Exact recorded torch wheel must be staged before offline install')
        selected = requested
    elif original.returncode:
        listing = run('available-versions', pip+['index', 'versions', 'torch', '--index-url', index])
        match = re.search(r'Available versions: (.+)', listing.stdout)
        if not match:
            raise RuntimeError('Could not parse compatible stable CPU versions')
        versions = [v.strip() for v in match.group(1).split(',')]
        # pip index filters wheels for the current interpreter/platform.
        versions = [v for v in versions if re.fullmatch(r'\d+\.\d+\.\d+\+cpu', v)]
        if not versions:
            raise RuntimeError('No compatible stable CPU build was returned')
        numeric = lambda v: tuple(map(int, v.split('+')[0].split('.')))
        target = numeric(requested)
        # Prefer the nearest release not newer than the recorded release.
        below = [v for v in versions if numeric(v) <= target]
        selected = max(below, key=numeric) if below else min(versions, key=numeric)
    else:
        selected = requested
    if not args.offline:
        run('download', pip+['download', '--index-url', index, '--dest', str(wheels), 'torch=='+selected])
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(wheels.glob('*.whl'))}
    (root/'wheel_hashes.json').write_text(json.dumps(hashes, indent=2))
    run('install', pip+['install', '--no-index', '--find-links', str(wheels), 'torch=='+selected])
    frozen = run('pip-freeze', pip+['freeze', '--all'])
    (root/'pip-freeze.txt').write_text(frozen.stdout)
    probe = """import pandas, pyarrow
import torch, numpy, scipy, sklearn, joblib, threadpoolctl
import json, platform, sys
torch.set_num_threads(4)
torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)
print(json.dumps(dict(python=sys.version, platform=platform.platform(), torch=torch.__version__,
 cpu_model=next((line.split(':',1)[1].strip() for line in open('/proc/cpuinfo') if line.startswith('model name')), ''),
 blas=threadpoolctl.threadpool_info(), torch_build=torch.__config__.show(),
 pandas=pandas.__version__, pyarrow=pyarrow.__version__, numpy=numpy.__version__, scipy=scipy.__version__,
 sklearn=sklearn.__version__, joblib=joblib.__version__, threadpoolctl=threadpoolctl.__version__,
 cuda_available=torch.cuda.is_available(), num_threads=torch.get_num_threads(),
 interop_threads=torch.get_num_interop_threads(), deterministic=torch.are_deterministic_algorithms_enabled()), indent=2))
"""
    result = run('import-smoke', [python, '-c', probe])
    provenance = dict(label='calibration env, not final lock', requested=requested, selected=selected,
                      original_wheel_obtainable=original.returncode == 0,
                      job_id=os.environ['SLURM_JOB_ID'], elapsed_s=time.time()-start,
                      system_site_packages=True, index=index, wheel_sha256=hashes,
                      dns_overrides=json.loads(args.dns_overrides.read_text()) if args.dns_overrides else None,
                      import_probe=json.loads(result.stdout))
    (root/'environment.json').write_text(json.dumps(provenance, indent=2))
    text = '# Shared CPU torch calibration environment\n\ncalibration env, not final lock\n\n'
    text += 'This venv uses Python 3.13.9 and system packages from anaconda3/2025.12. '
    text += 'Its package listing is evidence, not a reconstructed historical lock.\n\n'
    text += f'Requested torch: {requested}. Resolved torch: {selected}. '
    text += f'Original wheel obtainable: {original.returncode == 0}. Slurm job: {os.environ["SLURM_JOB_ID"]}.\n\n'
    text += 'Import smoke loads pandas and pyarrow before torch and verifies CPU-only execution.\n\n'
    text += 'See environment.json, wheel_hashes.json, pip-freeze.txt, and logs/ for complete evidence.\n\n'
    text += '| Wheel | SHA256 |\n|---|---|\n'
    text += ''.join(f'| {name} | {digest} |\n' for name, digest in hashes.items())+'\n'
    text += '```json\n'+result.stdout.strip()+'\n```\n'
    (root/'ENV_RECEIPT.md').write_text(text)
    print(json.dumps(provenance, indent=2), flush=True)


if __name__ == '__main__':
    main()
