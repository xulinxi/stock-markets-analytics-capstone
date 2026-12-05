#!/usr/bin/env bash
# Cron wrapper: run main.py from the repository root with the project's venv and log to logs/.
#
#   scripts/run_pipeline.sh crypto full            # incremental download + signals (hourly)
#   scripts/run_pipeline.sh us_stocks full         # after the US close (weekdays)
#   scripts/run_pipeline.sh all fast               # no download, stored data only
#
# Example crontab (crontab -e), times in the machine's local zone; adjust the path:
#   5 * * * *    /path/to/repo/scripts/run_pipeline.sh crypto full
#   30 22 * * 1-5 /path/to/repo/scripts/run_pipeline.sh us_stocks full
# 22:30 assumes the machine clock is UTC (after the 16:00 New York close, also in summer);
# on a machine set to New York time use "30 16 * * 1-5" instead.
set -euo pipefail
MARKET="${1:-all}"
MODE="${2:-full}"
if [ $# -ge 2 ]; then shift 2; else shift $#; fi
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
PY="$REPO/.venv/bin/python"
[ -x "$PY" ] || PY="$(command -v python3)"
mkdir -p logs
LOG="logs/pipeline_$(date -u +%Y%m%d).log"
echo "=== $(date -u +%Y-%m-%dT%H:%M:%SZ) market=$MARKET mode=$MODE $* ===" >> "$LOG"
rc=0
"$PY" -W ignore main.py --market "$MARKET" --mode "$MODE" "$@" >> "$LOG" 2>&1 || rc=$?
echo "=== exit $rc ===" >> "$LOG"
exit "$rc"
