#!/usr/bin/env bash
# Full protocol, unattended: survives closing the terminal / ssh session; resumable (re-run the same command).
#   ./run_all.sh [N_WORKERS] [DB_DIR]
#   progress:  python -m protocol.status        stop:  ./stop_all.sh
cd "$(dirname "$0")"
NCPU=$(nproc 2>/dev/null || sysctl -n hw.ncpu)
N=${1:-$(( NCPU < 16 ? NCPU : 16 ))}          # capped at 16 cores (launch.py enforces it too)
DB=${2:-}
mkdir -p results/protocol
nohup python launch.py --workers "$N" ${DB:+--db-dir "$DB"} > results/protocol/launch.out 2>&1 &
echo $! > results/protocol/launch.pid
echo "started $N workers (supervisor pid $(cat results/protocol/launch.pid)); log: results/protocol/launch.out"
echo "progress: python -m protocol.status"
