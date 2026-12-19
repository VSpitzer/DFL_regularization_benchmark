#!/usr/bin/env bash
# The epfyn suite (epfy with 6 and 24 items), unattended (survives closing the terminal; resumable: re-run the same command).
#   ./run_epfyn.sh [N_WORKERS] [DB_DIR]      progress: python -m protocol.status --suite epfyn      stop: ./stop_all.sh
# Result to copy back: results/protocol_epfyn_results.jsonl.gz
cd "$(dirname "$0")"
NCPU=$(nproc 2>/dev/null || sysctl -n hw.ncpu)
N=${1:-$(( NCPU < 16 ? NCPU : 16 ))}
DB=${2:-}
mkdir -p results/protocol_epfyn
nohup python launch.py --suite epfyn --workers "$N" ${DB:+--db-dir "$DB"} > results/protocol_epfyn/launch.out 2>&1 &
echo $! > results/protocol_epfyn/launch.pid
echo "started $N workers (supervisor pid $(cat results/protocol_epfyn/launch.pid)); log: results/protocol_epfyn/launch.out"
echo "progress: python -m protocol.status --suite epfyn"
