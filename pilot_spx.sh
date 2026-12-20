#!/usr/bin/env bash
# Short pilot of the spx suite (the portfolio on S&P 500 data): every arm on 1 cell, 6 trials, 2 fresh seeds;
# then the time estimate of the full suite.   ./pilot_spx.sh [N_WORKERS]   (default: cores, at most 16)
cd "$(dirname "$0")"
NCPU=$(nproc 2>/dev/null || sysctl -n hw.ncpu)
N=${1:-$(( NCPU < 16 ? NCPU : 16 ))}
rm -rf results/protocol_spx_pilot
python launch.py --suite spx --pilot --workers "$N" 2>&1 | tee results/pilot_spx_report.txt
