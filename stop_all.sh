#!/usr/bin/env bash
# Stop the supervisor and its workers (the run resumes where it stopped with ./run_all.sh).
cd "$(dirname "$0")"
[ -f results/protocol/launch.pid ] && kill "$(cat results/protocol/launch.pid)" 2>/dev/null
pkill -f "run_protocol.py --worker" 2>/dev/null
echo stopped
