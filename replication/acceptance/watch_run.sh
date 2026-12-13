#!/usr/bin/env bash
# Emit one line per new problem or milestone. usage: watch_run.sh BASE
BASE="$1"; RUN="${ACCEPT_RUN:-$BASE/run}"; H="${ACCEPT_HARNESS:-$BASE/harness}"; declare -A seen
while true; do
  for f in "$RUN"/work/failures/*.json; do [ -e "$f" ] && [ -z "${seen[$f]:-}" ] && seen[$f]=1 && echo "TASK FAILURE $(basename $f)"; done
  for f in "$H"/evidence/jobs/*.allowlist.json.gz; do [ -e "$f" ] || continue; [ -n "${seen[$f]:-}" ] && continue; seen[$f]=1
    v=$(zcat "$f" | python3 -c "import json,sys;d=json.load(sys.stdin);print(d['verdict'])"); [ "$v" != PASS ] && echo "ALLOWLIST $v $(basename $f)"; done
  [ -e "$H/STOP_LOW_DISK" ] && [ -z "${seen[disk]:-}" ] && seen[disk]=1 && echo "LOW DISK $(cat $H/STOP_LOW_DISK)"
  if [ -f "$RUN/work/job_index.json" ]; then
    ids=$(python3 -c "import json;print(','.join(v['job_id'] for v in json.load(open('$RUN/work/job_index.json')).values()))")
    sacct -j "$ids" -X -n -P -o jobid,jobname,state,exitcode 2>/dev/null | grep -E 'FAILED|TIMEOUT|OUT_OF_ME|NODE_FAIL' | while IFS='|' read -r j n s e; do k="job$j"; echo "$k $n $s $e"; done | sort -u > "$H/.bad_now"
    while read -r line; do k=${line%% *}; [ -z "${seen[$k]:-}" ] && { seen[$k]=1; echo "JOB $line"; }; done < "$H/.bad_now"
  fi
  u=$(tail -1 "$H/evidence/disk.csv" | cut -d, -f2); if python3 -c "import sys;sys.exit(0 if float('$u')>=410 else 1)" 2>/dev/null && [ -z "${seen[du]:-}" ]; then seen[du]=1; echo "DISK USED ${u} GiB (450 GB = 419 GiB)"; fi
  fr=$(tail -1 "$H/evidence/disk.csv" | cut -d, -f4); if python3 -c "import sys;sys.exit(0 if float('$fr')<55 else 1)" 2>/dev/null && [ -z "${seen[fr]:-}" ]; then seen[fr]=1; echo "FREE LOW ${fr} GiB (< 55)"; fi
  pgrep -f 'pipeline/run.py --raw' >/dev/null || { [ -z "${seen[l]:-}" ] && seen[l]=1 && echo "LAUNCHER not running"; }
  sleep 120
done
