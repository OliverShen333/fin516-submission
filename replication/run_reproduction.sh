#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
exec "${FIN516_PYTHON:-python3}" "$ROOT/replication/pipeline/run.py" "$@"
