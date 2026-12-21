#!/usr/bin/env bash
# The epfyk suite (epfy, clipping with a searched radius), unattended (survives closing the terminal; resumable: re-run the same command).
#   ./run_epfyk.sh [N_WORKERS] [DB_DIR]      progress: python -m protocol.status --suite epfyk      stop: ./stop_all.sh
# Result to copy back: results/protocol_epfyk_results.jsonl.gz
cd "$(dirname "$0")"
NCPU=$(nproc 2>/dev/null || sysctl -n hw.ncpu)
N=${1:-$(( NCPU < 16 ? NCPU : 16 ))}
DB=${2:-}
mkdir -p results/protocol_epfyk
nohup python launch.py --suite epfyk --workers "$N" ${DB:+--db-dir "$DB"} > results/protocol_epfyk/launch.out 2>&1 &
echo $! > results/protocol_epfyk/launch.pid
echo "started $N workers (supervisor pid $(cat results/protocol_epfyk/launch.pid)); log: results/protocol_epfyk/launch.out"
echo "progress: python -m protocol.status --suite epfyk"
