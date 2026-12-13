#!/usr/bin/env bash
# Sample scratch quota use and run-root size; write evidence/disk.csv; touch STOP_LOW_DISK if free < LIMIT GB.
# The quota command (checkquota) and the line pattern are site specific; override with QUOTA_LINE_PATTERN.
# usage: disk_watch.sh HARNESS RUN [INTERVAL_S=300] [MIN_FREE_GB=40]
HARNESS="$1"; RUN="$2"; INT="${3:-300}"; MIN="${4:-40}"
mkdir -p "$HARNESS/evidence"
OUT="$HARNESS/evidence/disk.csv"
[ -s "$OUT" ] || echo "utc,quota_used_gib,quota_limit_gib,free_gib,run_root_gib" > "$OUT"
n=0
while true; do
  line=$(checkquota 2>/dev/null | awk -v pat="${QUOTA_LINE_PATTERN:-scratch}" '$0 ~ pat {print $5, $6}' | head -1)
  used=$(echo "$line" | awk '{gsub("GiB","",$1); print $1}'); limit=$(echo "$line" | awk '{gsub("GiB","",$2); print $2}')
  free=$(python3 -c "print(round(float('$limit')-float('$used'),1))" 2>/dev/null || echo NA)
  runsz=NA
  if [ $((n % 12)) -eq 0 ] && [ -d "$RUN" ]; then runsz=$(du -s --block-size=1G "$RUN" 2>/dev/null | cut -f1); fi
  echo "$(date -u +%FT%TZ),$used,$limit,$free,$runsz" >> "$OUT"
  if [ "$free" != NA ] && python3 -c "import sys; sys.exit(0 if float('$free')<float('$MIN') else 1)"; then
    echo "$(date -u +%FT%TZ) free ${free} GiB < ${MIN}" >> "$HARNESS/STOP_LOW_DISK"
  fi
  n=$((n+1)); sleep "$INT"
done
