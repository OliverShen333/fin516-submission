#!/usr/bin/env bash
# Rebuild a snapshot in an isolated directory; never writes to the source paper/build.
set -eo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BUILD_ROOT="${FIN516_BUILD_ROOT:-${TMPDIR:-/tmp}}"
mkdir -p "$BUILD_ROOT"
WORK="$(mktemp -d "$BUILD_ROOT/fin516-paper.XXXXXX")"
echo "Retained build directory: $WORK"
tar -C "$ROOT" --exclude='paper/build' --exclude='__pycache__' -cf - paper | tar -C "$WORK" -xf -
ln -s "$ROOT/results" "$WORK/results"
bash "$WORK/paper/figures/make_all.sh" > "$WORK/artifacts.log" 2>&1
bash "$WORK/paper/build.sh" > "$WORK/latex.log" 2>&1
echo "PDF: $WORK/paper/build/main.pdf"
echo "Logs: $WORK/artifacts.log and $WORK/latex.log"
