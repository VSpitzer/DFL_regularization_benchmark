"""Progress of a run of the protocol.

    python -m protocol.status [--root results/protocol]

Studies done / total, TPE trials and final runs logged against the expected numbers, throughput over the last
hour, and a rough time to completion.
"""
import argparse
import glob
import hashlib
import json
import os
import time

from . import arms as A
from . import seeds as S
from . import problems as PR


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="")
    ap.add_argument("--suite", default="main", choices=sorted(A.SUITES))
    a = ap.parse_args()
    a.root = a.root or os.path.join("results", "protocol" if a.suite == "main" else f"protocol_{a.suite}")
    dd = os.path.join(a.root, "done")
    done = set(os.listdir(dd)) if os.path.isdir(dd) else set()
    h = lambda s: hashlib.md5(s.encode()).hexdigest()
    sts = A.studies(a.suite)
    n_done = sum(h(s.id) in done for s in sts)
    n_base = sum(h(f"baseline|{c}") in done for c in A.SUITES[a.suite])
    exp_trials = sum(s.checkpoints[-1] for s in sts)
    exp_final = sum(len(S.FINAL_SEEDS) * len(s.checkpoints) * (PR.ELEC_BLOCKS if A.family(s.cell) == "elec" else 1)
                    for s in sts)
    trials = finals = recent_trials = 0
    now, last = time.time(), {}
    for f in glob.glob(os.path.join(a.root, "logs", "w*.jsonl")):
        with open(f) as fh:
            for line in fh:
                is_trial, is_final = '"stage":"trial"' in line, '"stage":"final"' in line
                if not (is_trial or is_final):
                    continue
                trials += is_trial
                finals += is_final
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                t = r.get("time", 0)
                recent_trials += is_trial and now - t < 3600
                last[r.get("worker")] = max(last.get(r.get("worker"), 0), t)
    print(f"studies done {n_done}/{len(sts)}   baselines {n_base}/{len(A.SUITES[a.suite])}")
    print(f"TPE trials {trials}/{exp_trials} ({100 * trials / exp_trials:.1f}%)   final runs {finals}/{exp_final}")
    print(f"last hour: {recent_trials} trials; workers active in the last 10 min: {sum(now - t < 600 for t in last.values())}")
    if recent_trials:
        print(f"rough time to completion at this rate: {(exp_trials - trials) / recent_trials:.1f} h")


if __name__ == "__main__":
    main()
