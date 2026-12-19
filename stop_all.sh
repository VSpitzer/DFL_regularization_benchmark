#!/usr/bin/env bash
# Stop the supervisors and their workers, main protocol and epfy suite (a run resumes with the same start command).
cd "$(dirname "$0")"
for f in results/protocol/launch.pid results/protocol_epfy/launch.pid; do
  [ -f "$f" ] && kill "$(cat "$f")" 2>/dev/null
done
pkill -f "run_protocol.py --worker" 2>/dev/null
echo stopped
