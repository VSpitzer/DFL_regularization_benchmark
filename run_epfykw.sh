#!/usr/bin/env bash
# The epfykw suite (epfy, clipping radius searched over [0.001, 10]), unattended (survives closing the terminal; resumable: re-run the same command).
#   ./run_epfykw.sh [N_WORKERS] [DB_DIR]      progress: python -m protocol.status --suite epfykw      stop: ./stop_all.sh
# Result to copy back: results/protocol_epfykw_results.jsonl.gz
cd "$(dirname "$0")"
NCPU=$(nproc 2>/dev/null || sysctl -n hw.ncpu)
N=${1:-$(( NCPU < 16 ? NCPU : 16 ))}
DB=${2:-}
mkdir -p results/protocol_epfykw
nohup python launch.py --suite epfykw --workers "$N" ${DB:+--db-dir "$DB"} > results/protocol_epfykw/launch.out 2>&1 &
echo $! > results/protocol_epfykw/launch.pid
echo "started $N workers (supervisor pid $(cat results/protocol_epfykw/launch.pid)); log: results/protocol_epfykw/launch.out"
echo "progress: python -m protocol.status --suite epfykw"
