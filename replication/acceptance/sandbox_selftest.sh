#!/usr/bin/env bash
# Slurm job body: verify the sandbox by deliberate forbidden accesses.
# Optional: FIN516_SELFTEST_FORBIDDEN, a colon-separated list of extra paths that must be unreadable.
# usage (via sbatch): sandbox_selftest.sh RELEASE RAW RUN WHEELHOUSE DENYFILE OUTDIR ACCDIR
set -eo pipefail
set +u
module purge; module load anaconda3/2025.12
set -u
REL="$1"; RAW="$2"; RUN="$3"; WHEEL="$4"; DENY="$5"; OUT="$6"
ACC="$7"
mkdir -p "$OUT" "$RUN/work"; cp "$ACC/sandbox_probe.py" "$OUT/"
STORED=$(find "$REL/replication/stored_results" -name '*.csv' | sort | sed -n 1p)
RAWFILE=$(find "$RAW" -name '*.zip' | sort | sed -n 1p)
export FIN516_ACCEPT_HARNESS="$(dirname "$RUN")/harness_selftest"
export FIN516_RUN_ROOT="$RUN" FIN516_PACKAGE_DIR="$REL/replication" FIN516_RAW_DIR="$RAW" FIN516_WHEELHOUSE="$WHEEL" FIN516_ACCEPT_DENY_FILE="$DENY" FIN516_ACCEPT_KEEP_TRACE=1
python - "$REL" "$RAW" "$RUN" "$WHEEL" "$STORED" "$RAWFILE" "$OUT" <<'PY'
import json, sys, os
home = os.path.expanduser('~')
rel, raw, run, wheel, stored, rawfile, out = sys.argv[1:]
spec = dict(
  forbidden_read=[home, home+'/.bashrc'] + [x for x in os.environ.get('FIN516_SELFTEST_FORBIDDEN', '').split(':') if x],
  baseline_read=[stored, rel+'/replication/paper/ledger/ledger.csv', rel+'/replication/paper/ledger/ledger_macros.tex',
                 rel+'/replication/paper/ledger_ci_macros.tex', rel+'/paper/build/main.pdf',
                 rel+'/replication/paper/tables/tab_bridge.tex', rel+'/replication/paper/figures/fig_models.pdf',
                 rel+'/replication/ledger_numeric_reference.json', rel+'/docs/replication_comparison.json'],
  allowed_read=[rel+'/replication/config.py', rel+'/replication/pipeline/run.py', rel+'/replication/paper/main.tex' if os.path.exists(rel+'/replication/paper/main.tex') else rel+'/replication/README.md', rawfile, wheel+'/'+sorted(os.listdir(wheel))[0], '/usr/bin/python3'],
  forbidden_write=[rel+'/replication/config.py', rel+'/probe_write.txt', rawfile, raw+'/probe_write.txt', wheel+'/probe.txt', '/usr/probe.txt', '/etc/probe.txt'],
  allowed_write=[run+'/work/probe_write.txt', run+'/sandbox/'+'home'+'/x'] )
json.dump(spec, open(out+'/probe_spec.json','w'), indent=1)
PY
for PROFILE in production comparison; do
  STAGE=$PROFILE
  # production profile is exercised under stage name "probe" (denied baseline); comparison under "comparison"
  [ "$PROFILE" = production ] && STAGE=probe
  set +e
  "$ACC/job_wrapper.sh" "$STAGE" -- /usr/bin/time -v bash -c "mkdir -p \$HOME && python '$OUT/sandbox_probe.py' $PROFILE '$OUT/probe_spec.json' > '$OUT/probe_$PROFILE.json'"
  echo "$PROFILE wrapper exit $?" | tee -a "$OUT/selftest.log"
  set -e
done
cp "$FIN516_ACCEPT_HARNESS"/evidence/jobs/*.json* "$OUT"/ 2>/dev/null || true
