"""Runtime configuration for stored-result and raw-data paths."""
from pathlib import Path
import json
import os
import sys

PACKAGE_DIR = Path(__file__).resolve().parent
REPO_DIR = Path(os.environ.get("FIN516_REPO_DIR", str(Path(os.environ.get("FIN516_WORK_DIR", str(PACKAGE_DIR / "_work"))) / "research_layout"))).expanduser().resolve()
_raw_dir = os.environ.get("FIN516_RAW_DIR")
_raw_root = os.environ.get("FIN516_RAW_ROOT")
if _raw_dir and _raw_root and Path(_raw_dir).resolve() != Path(_raw_root).resolve():
    raise ValueError("FIN516_RAW_DIR and FIN516_RAW_ROOT disagree")
RAW_DIR = Path(_raw_dir or _raw_root or (PACKAGE_DIR / "raw")).expanduser().resolve()
WORK_DIR = Path(os.environ.get("FIN516_WORK_DIR", str(PACKAGE_DIR / "_work"))).expanduser().resolve()
DATA_DIR = Path(os.environ.get("FIN516_DATA_DIR", str(WORK_DIR / "data"))).expanduser().resolve()
RESULTS_DIR = Path(os.environ.get("FIN516_RESULTS_DIR", str(PACKAGE_DIR / "stored_results"))).expanduser().resolve()
MODE = os.environ.get("FIN516_MODE", "stored")
if MODE == "rerun" and "FIN516_RESULTS_DIR" not in os.environ:
    raise ValueError("Raw reruns require FIN516_RESULTS_DIR under the selected run root")
PAPER_DIR = Path(os.environ.get("FIN516_PAPER_DIR", str(PACKAGE_DIR / "paper"))).expanduser().resolve()
PYTHON = os.environ.get("FIN516_PYTHON", sys.executable)
PARTITION = os.environ.get("FIN516_PARTITION", "")
QOS = os.environ.get("FIN516_QOS", "")
ACCOUNT = os.environ.get("FIN516_ACCOUNT", "")
PYTHON_MODULE = os.environ.get("FIN516_PYTHON_MODULE", "anaconda3/2025.12")


def prepare_layout():
    """Create writable roots and a code-only compatibility tree during init."""
    for path in (WORK_DIR, DATA_DIR, RESULTS_DIR, PAPER_DIR):
        path.mkdir(parents=True, exist_ok=True)
    REPO_DIR.mkdir(parents=True, exist_ok=True)
    for name, source in (("results", RESULTS_DIR), ("paper", PAPER_DIR)):
        destination = REPO_DIR / name
        if destination.is_symlink():
            if destination.resolve() != source.resolve():
                raise RuntimeError(f"Compatibility link changed: {destination}")
        elif destination.exists():
            raise RuntimeError(f"Refusing to replace existing path: {destination}")
        else:
            destination.symlink_to(source, target_is_directory=True)
    mapping = json.loads((PACKAGE_DIR / "source_map.json").read_text())
    for original, copied in mapping.items():
        if original.startswith(("code/", "legacy/")):
            destination, source = REPO_DIR / original, PACKAGE_DIR / copied
            destination.parent.mkdir(parents=True, exist_ok=True)
            if destination.exists() and destination.resolve() == source.resolve():
                continue  # A registered directory alias already exposes this file.
            if destination.is_symlink():
                if destination.resolve() != source.resolve():
                    raise RuntimeError(f"Compatibility link changed: {destination}")
            elif destination.exists():
                raise RuntimeError(f"Refusing to replace existing path: {destination}")
            else:
                destination.symlink_to(source, target_is_directory=source.is_dir())
    for directory in (REPO_DIR / "legacy/scripts", PACKAGE_DIR / "code/01_data/legacy",
                      PACKAGE_DIR / "code/02_events/legacy"):
        if str(directory) not in sys.path:
            sys.path.append(str(directory))


def resolve(kind, suffix=""):
    roots = {"repo": REPO_DIR, "package": PACKAGE_DIR, "raw": RAW_DIR,
             "data": DATA_DIR, "results": RESULTS_DIR, "work": WORK_DIR,
             "paper": PAPER_DIR, "user": Path.home(), "legacy": REPO_DIR / "legacy"}
    if kind == "python":
        return PYTHON
    return str(roots[kind] / suffix)
