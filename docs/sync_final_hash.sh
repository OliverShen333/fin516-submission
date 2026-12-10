#!/usr/bin/env bash
# Record the checked-out revision and actual delivery bytes; safe to repeat.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
"${FIN516_PYTHON:-python3}" - "$ROOT" <<'PY'
from pathlib import Path
import hashlib
import subprocess
import sys

root = Path(sys.argv[1])
head = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
paths = ["paper/build/main.pdf",
         "results/2026-12-05_paper_draft_v4/main_v4_edit12.pdf",
         "slides/build/slides.pdf", "results/2026-12-07_slides/slides.pdf"]
# Read every input before changing documentation; missing deliveries are errors.
hashes = [(p, hashlib.sha256((root / p).read_bytes()).hexdigest()) for p in paths]
start, end = "<!-- FINAL_HASHES_BEGIN -->", "<!-- FINAL_HASHES_END -->"
block = "\n".join([start, f"Snapshot git HEAD: `{head}`.", "",
                    "| Artifact | SHA256 |", "|---|---|"] +
                   [f"| `{p}` | `{digest}` |" for p, digest in hashes] + [end])
updates = []
for name in ("README.md", "docs/REPLICATION_CHECKLIST.md"):
    path = root / name
    text = path.read_text()
    if text.count(start) != 1 or text.count(end) != 1:
        raise SystemExit(f"Expected one final-hash marker pair in {name}")
    a, b = text.index(start), text.index(end) + len(end)
    if a >= b:
        raise SystemExit(f"Invalid final-hash marker order in {name}")
    updates.append((path, text[:a] + block + text[b:]))
for path, text in updates:
    path.write_text(text)
print(f"Synchronized {head} and {len(hashes)} artifact hashes in both documents.")
PY
