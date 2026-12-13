"""Record platform details and import the full locked numerical stack."""
import argparse
import importlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

from importlib.metadata import PackageNotFoundError, version
import shutil

REQUIREMENTS = Path(__file__).resolve().parents[1] / "requirements.txt"


def paper_toolchain():
    tools = {}
    for program in ('pdflatex', 'bibtex', 'gs', 'kpsewhich'):
        if not shutil.which(program):
            raise RuntimeError(f'Paper toolchain: install {program} on the compute nodes or load its site module.')
        tools[program] = subprocess.check_output([program, '--version'], text=True).splitlines()[0]
    packages = ('geometry', 'fontenc', 'inputenc', 'lmodern', 'amsmath', 'amssymb', 'booktabs',
                'array', 'graphicx', 'longtable', 'natbib', 'xcolor', 'hyperref', 'microtype',
                'float', 'placeins', 'caption')
    for resource in [*(p + '.sty' for p in packages), 'lmr10.pfb', 'plainnat.bst']:
        result = subprocess.run(['kpsewhich', resource], capture_output=True, text=True)
        if result.returncode or not result.stdout.strip():
            raise RuntimeError(f'Paper toolchain: missing {resource} on the compute node.')
    return tools


def installed_versions():
    expected = dict(line.strip().split('==') for line in REQUIREMENTS.read_text().splitlines() if '==' in line)
    actual = {}
    for package in expected:
        try:
            actual[package] = version(package)
        except PackageNotFoundError:
            actual[package] = None
    differences = {p: (expected[p], actual[p]) for p in expected if expected[p] != actual[p]}
    if differences:
        raise RuntimeError(f'Installed versions differ from requirements.txt: {differences}')
    return actual


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--versions-only', action='store_true')
    args = parser.parse_args()
    actual = installed_versions()
    if args.versions_only:
        return
    tools = paper_toolchain()
    for name in ("pandas", "pyarrow", "numpy", "scipy", "sklearn", "numba", "matplotlib",
                 "PIL", "requests", "joblib", "threadpoolctl", "torch"):
        importlib.import_module(name)
    import numpy as np
    import torch
    if torch.cuda.is_available():
        raise RuntimeError("Expected CPU-only torch build")
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    details = {"python": sys.version, "os": platform.platform(), "glibc": platform.libc_ver(),
               "cpu": platform.processor(), "torch": torch.__version__, "locked_versions": actual,
               "threads": {"intraop": torch.get_num_threads(), "interop": torch.get_num_interop_threads()},
               "deterministic": torch.are_deterministic_algorithms_enabled(),
               "blas": np.__config__.CONFIG.get("Build Dependencies", {}),
               "paper_toolchain": tools}
    out = Path(os.environ.get("FIN516_WORK_DIR", ".")) / "environment.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(details, indent=2, default=str) + "\n")
    print(json.dumps(details, indent=2, default=str))


if __name__ == '__main__':
    main()
