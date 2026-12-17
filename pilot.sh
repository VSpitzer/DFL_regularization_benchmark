#!/usr/bin/env bash
# Short pilot: one study per (family, method, arm) on 5 cells, 6 trials (8 for A0 and R), 2 fresh seeds, 3-point
# sensitivity; then prints the time estimate of the full protocol for this machine.
#   ./pilot.sh [N_WORKERS]          (default: number of cores)
cd "$(dirname "$0")"
NCPU=$(nproc 2>/dev/null || sysctl -n hw.ncpu)
N=${1:-$(( NCPU < 16 ? NCPU : 16 ))}          # capped at 16 cores (launch.py enforces it too)
rm -rf results/protocol_pilot          # a pilot always starts from scratch
python launch.py --pilot --workers "$N" 2>&1 | tee results/pilot_report.txt
