#!/usr/bin/env bash
# Short pilot of the ff12v suite (the Fama-French 12 industries, weekly realized volatilities): every arm on 1 cell, 6 trials, 2 fresh seeds;
# then the time estimate of the full suite.   ./pilot_ff12v.sh [N_WORKERS]   (default: cores, at most 16)
cd "$(dirname "$0")"
NCPU=$(nproc 2>/dev/null || sysctl -n hw.ncpu)
N=${1:-$(( NCPU < 16 ? NCPU : 16 ))}
rm -rf results/protocol_ff12v_pilot
python launch.py --suite ff12v --pilot --workers "$N" 2>&1 | tee results/pilot_ff12v_report.txt
