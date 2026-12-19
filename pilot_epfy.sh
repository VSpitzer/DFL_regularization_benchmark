#!/usr/bin/env bash
# Short pilot of the epfy suite (the earlier EPF portfolio, 5 markets): every arm on 2 cells, 6 trials, 2 fresh seeds;
# then the time estimate of the full suite.   ./pilot_epfy.sh [N_WORKERS]   (default: cores, at most 16)
cd "$(dirname "$0")"
NCPU=$(nproc 2>/dev/null || sysctl -n hw.ncpu)
N=${1:-$(( NCPU < 16 ? NCPU : 16 ))}
rm -rf results/protocol_epfy_pilot
python launch.py --suite epfy --pilot --workers "$N" 2>&1 | tee results/pilot_epfy_report.txt
