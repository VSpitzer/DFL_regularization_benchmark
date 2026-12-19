#!/usr/bin/env bash
# The epfy suite, unattended (survives closing the terminal; resumable: re-run the same command).
#   ./run_epfy.sh [N_WORKERS] [DB_DIR]      progress: python -m protocol.status --suite epfy      stop: ./stop_all.sh
# Result to copy back: results/protocol_epfy_results.jsonl.gz
cd "$(dirname "$0")"
NCPU=$(nproc 2>/dev/null || sysctl -n hw.ncpu)
N=${1:-$(( NCPU < 16 ? NCPU : 16 ))}
DB=${2:-}
mkdir -p results/protocol_epfy
nohup python launch.py --suite epfy --workers "$N" ${DB:+--db-dir "$DB"} > results/protocol_epfy/launch.out 2>&1 &
echo $! > results/protocol_epfy/launch.pid
echo "started $N workers (supervisor pid $(cat results/protocol_epfy/launch.pid)); log: results/protocol_epfy/launch.out"
echo "progress: python -m protocol.status --suite epfy"
