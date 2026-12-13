"""Record platform details and import the full locked numerical stack."""
import importlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

for name in ("pandas", "pyarrow", "numpy", "scipy", "sklearn", "numba", "matplotlib", "PIL", "requests", "joblib", "threadpoolctl", "torch"):
    importlib.import_module(name)
import torch
if sys.version_info[:3] != (3, 13, 9):
    raise RuntimeError(f"Expected Python 3.13.9, got {sys.version_info[:3]}")
torch.set_num_threads(4)
torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)
details = {"python": sys.version, "os": platform.platform(), "glibc": platform.libc_ver(),
           "cpu": platform.processor(), "torch": torch.__version__,
           "threads": {"intraop": torch.get_num_threads(), "interop": torch.get_num_interop_threads()},
           "deterministic": torch.are_deterministic_algorithms_enabled()}
expected = {"numpy": "2.3.5", "pandas": "2.3.3", "matplotlib": "3.10.6", "pyarrow": "21.0.0",
            "scipy": "1.16.3", "scikit-learn": "1.7.2", "Pillow": "12.0.0", "requests": "2.32.5",
            "numba": "0.62.1", "joblib": "1.5.2", "threadpoolctl": "3.5.0", "torch": "2.15.0+cpu"}
from importlib.metadata import version
actual = {package: version(package) for package in expected}
details["locked_versions"] = actual
if actual != expected:
    raise RuntimeError(f"Package versions differ from requirements.lock: {actual}")
if torch.cuda.is_available():
    raise RuntimeError("Expected CPU-only torch build")
for cmd, key in ((["ldd", "--version"], "ldd"), (["pdflatex", "--version"], "pdflatex"),
                 (["gs", "--version"], "ghostscript")):
    try:
        details[key] = subprocess.run(cmd, capture_output=True, text=True).stdout.splitlines()[0]
    except (OSError, IndexError):
        details[key] = "unavailable"
try:
    import numpy as np
    details["blas"] = np.__config__.CONFIG.get("Build Dependencies", {})
except Exception:
    details["blas"] = "unknown"
out = Path(os.environ.get("FIN516_WORK_DIR", ".")) / "environment.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(details, indent=2, default=str) + "\n")
print(json.dumps(details, indent=2, default=str))
