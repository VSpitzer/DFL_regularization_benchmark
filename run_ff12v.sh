#!/usr/bin/env bash
# The ff12v suite (the Fama-French 12 industries, weekly realized volatilities), unattended (survives closing the terminal; resumable: re-run the same command).
#   ./run_ff12v.sh [N_WORKERS] [DB_DIR]      progress: python -m protocol.status --suite ff12v      stop: ./stop_all.sh
# Result to copy back: results/protocol_ff12v_results.jsonl.gz
cd "$(dirname "$0")"
NCPU=$(nproc 2>/dev/null || sysctl -n hw.ncpu)
N=${1:-$(( NCPU < 16 ? NCPU : 16 ))}
DB=${2:-}
mkdir -p results/protocol_ff12v
nohup python launch.py --suite ff12v --workers "$N" ${DB:+--db-dir "$DB"} > results/protocol_ff12v/launch.out 2>&1 &
echo $! > results/protocol_ff12v/launch.pid
echo "started $N workers (supervisor pid $(cat results/protocol_ff12v/launch.pid)); log: results/protocol_ff12v/launch.out"
echo "progress: python -m protocol.status --suite ff12v"
