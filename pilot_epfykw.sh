#!/usr/bin/env bash
# Short pilot of the epfykw suite (epfy, clipping radius searched over [0.001, 10]): every arm on 1 cell, 6 trials, 2 fresh seeds;
# then the time estimate of the full suite.   ./pilot_epfykw.sh [N_WORKERS]   (default: cores, at most 16)
cd "$(dirname "$0")"
NCPU=$(nproc 2>/dev/null || sysctl -n hw.ncpu)
N=${1:-$(( NCPU < 16 ? NCPU : 16 ))}
rm -rf results/protocol_epfykw_pilot
python launch.py --suite epfykw --pilot --workers "$N" 2>&1 | tee results/pilot_epfykw_report.txt
