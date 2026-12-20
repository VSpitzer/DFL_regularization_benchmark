#!/usr/bin/env bash
# Short pilot of the ff12 suite (the portfolio on the Fama-French 12 industries): every arm on 1 cell, 6 trials, 2 fresh seeds;
# then the time estimate of the full suite.   ./pilot_ff12.sh [N_WORKERS]   (default: cores, at most 16)
cd "$(dirname "$0")"
NCPU=$(nproc 2>/dev/null || sysctl -n hw.ncpu)
N=${1:-$(( NCPU < 16 ? NCPU : 16 ))}
rm -rf results/protocol_ff12_pilot
python launch.py --suite ff12 --pilot --workers "$N" 2>&1 | tee results/pilot_ff12_report.txt
