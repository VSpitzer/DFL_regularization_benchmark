#!/usr/bin/env bash
# The spx suite (the portfolio on S&P 500 data), unattended (survives closing the terminal; resumable: re-run the same command).
#   ./run_spx.sh [N_WORKERS] [DB_DIR]      progress: python -m protocol.status --suite spx      stop: ./stop_all.sh
# Result to copy back: results/protocol_spx_results.jsonl.gz
cd "$(dirname "$0")"
NCPU=$(nproc 2>/dev/null || sysctl -n hw.ncpu)
N=${1:-$(( NCPU < 16 ? NCPU : 16 ))}
DB=${2:-}
mkdir -p results/protocol_spx
nohup python launch.py --suite spx --workers "$N" ${DB:+--db-dir "$DB"} > results/protocol_spx/launch.out 2>&1 &
echo $! > results/protocol_spx/launch.pid
echo "started $N workers (supervisor pid $(cat results/protocol_spx/launch.pid)); log: results/protocol_spx/launch.out"
echo "progress: python -m protocol.status --suite spx"
