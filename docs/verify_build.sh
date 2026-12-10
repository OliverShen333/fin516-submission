#!/bin/bash
# Usage: bash docs/verify_build.sh [COMMIT=HEAD] [REFERENCE_PDF]
# One command verifies a later commit using its committed figures/tables as reference.
# Optional REFERENCE_PDF compares against an externally retained published PDF instead.
# All outputs stay in VERIFY_SCRATCH_ROOT (default: the project's scratch directory).
set -eo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
REV="$(git -C "$ROOT" rev-parse "${1:-HEAD}^{commit}")"
REFERENCE_PDF="${2:-}"
if ! git -C "$ROOT" diff --quiet "$REV" -- results; then
    echo "Tracked results differ from the requested commit; use matching results before verifying." >&2
    exit 1
fi
if [ -n "$REFERENCE_PDF" ]; then
    REFERENCE_PDF="$(realpath "$REFERENCE_PDF")"
    test -r "$REFERENCE_PDF"
fi
WORK_PARENT="${VERIFY_SCRATCH_ROOT:-/scratch/network/$USER/fin516/tmp_repro_paper}"
mkdir -p "$WORK_PARENT"
WORK="$(mktemp -d "$WORK_PARENT/commit-${REV:0:7}-XXXXXX")"
echo "Retained verification directory: $WORK"
if [ -n "$REFERENCE_PDF" ]; then
    cp "$REFERENCE_PDF" "$WORK/captured_reference.pdf"
    REF_SHA="$(sha256sum "$WORK/captured_reference.pdf" | cut -d ' ' -f 1)"
    if [ -n "${EXPECTED_REFERENCE_SHA256:-}" ] && [ "$REF_SHA" != "$EXPECTED_REFERENCE_SHA256" ]; then
        echo "Reference SHA256 does not match EXPECTED_REFERENCE_SHA256." >&2
        exit 1
    fi
fi
# Export only committed paper sources/artifacts, without creating or altering a worktree.
git -C "$ROOT" archive "$REV" paper | tar -x -C "$WORK"
mv "$WORK/paper" "$WORK/reference_paper"
cp -a "$WORK/reference_paper" "$WORK/paper"
ln -s "$ROOT/results" "$WORK/results"
# Keep the command list and generators from the same requested commit. Mixing
# today's launcher with an older tree can request scripts absent at that revision.
if [ -n "${FIN516_PYTHON_MODULE:-}" ]; then
    module load "$FIN516_PYTHON_MODULE"
fi
set -u
PYTHON="${FIN516_PYTHON:-python3}"
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
# Reference compilation uses committed figures and tables; the rebuilt copy regenerates both.
(cd "$WORK/reference_paper" && bash build.sh) > "$WORK/reference_build.log" 2>&1
if [ -n "$REFERENCE_PDF" ]; then
    cp "$WORK/captured_reference.pdf" "$WORK/reference_paper/build/main.pdf"
fi
(cd "$WORK/paper" && bash figures/make_all.sh) > "$WORK/artifact_build.log" 2>&1
(cd "$WORK/paper" && bash build.sh) > "$WORK/pdf_build.log" 2>&1
"$PYTHON" "$ROOT/docs/compare_paper_build.py" "$WORK/reference_paper" "$WORK/paper" "$WORK/comparison" > "$WORK/comparison.log"
"$PYTHON" -c 'from pathlib import Path
import json, sys
w = Path(sys.argv[1])
d = json.loads((w / "comparison/comparison.json").read_text())
manifest = {"commit": sys.argv[2], "reference_mode": "captured external PDF" if sys.argv[3] else "compiled committed artifacts",
            "reference_pdf_source": sys.argv[3], "reference_sha256": d["reference_sha256"],
            "rebuilt_sha256": d["rebuilt_sha256"], "directory": str(w)}
(w / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
assert d["pages"][0] == d["pages"][1]
assert d["boundary_pages"][0] == d["boundary_pages"][1]
assert not d["text_different_pages"]
assert len(d["page_pixels"]) == d["pages"][0]
assert all(v["same_shape"] and v["changed_pixels"] == 0 for v in list(d["page_pixels"].values()) + list(d["figures"].values()))
assert not d["table_differences"] and d["ledger_identical"] and d["tex_source_identical"]
print(json.dumps(manifest, indent=2))
print("PASS: pages", d["pages"], "boundary", d["boundary_pages"], "figures", len(d["figures"]),
      "text/pixel/table differences: 0")' "$WORK" "$REV" "$REFERENCE_PDF"
echo "Verification complete; outputs retained at $WORK"

