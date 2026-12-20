#!/usr/bin/env bash
# The ff12 suite (the portfolio on the Fama-French 12 industries), unattended (survives closing the terminal; resumable: re-run the same command).
#   ./run_ff12.sh [N_WORKERS] [DB_DIR]      progress: python -m protocol.status --suite ff12      stop: ./stop_all.sh
# Result to copy back: results/protocol_ff12_results.jsonl.gz
cd "$(dirname "$0")"
NCPU=$(nproc 2>/dev/null || sysctl -n hw.ncpu)
N=${1:-$(( NCPU < 16 ? NCPU : 16 ))}
DB=${2:-}
mkdir -p results/protocol_ff12
nohup python launch.py --suite ff12 --workers "$N" ${DB:+--db-dir "$DB"} > results/protocol_ff12/launch.out 2>&1 &
echo $! > results/protocol_ff12/launch.pid
echo "started $N workers (supervisor pid $(cat results/protocol_ff12/launch.pid)); log: results/protocol_ff12/launch.out"
echo "progress: python -m protocol.status --suite ff12"
