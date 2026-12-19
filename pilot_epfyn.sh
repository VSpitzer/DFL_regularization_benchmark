#!/usr/bin/env bash
# Short pilot of the epfyn suite (epfy with 6 and 24 items): every arm on 2 cells, 6 trials, 2 fresh seeds;
# then the time estimate of the full suite.   ./pilot_epfyn.sh [N_WORKERS]   (default: cores, at most 16)
cd "$(dirname "$0")"
NCPU=$(nproc 2>/dev/null || sysctl -n hw.ncpu)
N=${1:-$(( NCPU < 16 ? NCPU : 16 ))}
rm -rf results/protocol_epfyn_pilot
python launch.py --suite epfyn --pilot --workers "$N" 2>&1 | tee results/pilot_epfyn_report.txt
