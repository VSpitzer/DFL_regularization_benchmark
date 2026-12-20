"""Time estimate of the full protocol from the pilot's logs, and the pilot's checks.

    python -m protocol.estimate --root results/protocol_pilot --workers 20

Seconds per training run are measured per (family, method, arm) for the search runs and for the final runs (which
also compute the diagnostics); the full protocol's expected number of runs (protocol/freeze.expected_runs) is
multiplied by them. The pilot runs on 5 cells (one per family); its timings stand for every cell of the family.
"""
import argparse
import collections
import glob
import json
import os
import statistics

from . import arms as A
from . import problems as PR
from .freeze import expected_runs

IMBALANCE = 1.10        # queue tail and Optuna overhead


def load(root):
    recs = []
    for f in glob.glob(os.path.join(root, "logs", "w*.jsonl")):
        with open(f) as fh:
            for line in fh:
                try:
                    recs.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results/protocol_pilot")
    ap.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 1))
    ap.add_argument("--suite", default="main", choices=sorted(A.SUITES))
    a = ap.parse_args()
    recs = load(a.root)
    sec = collections.defaultdict(list)
    halving = collections.Counter()
    bad = []
    for r in recs:
        st = r.get("stage")
        if st in ("final", "sens"):
            fam = A.family(r["cell"])
            sec[(fam, r["method"], r["arm"], "final" if st == "final" else "search")].append(r["sec"])
            for k in ("val", "test"):
                if r.get(k) is None:
                    bad.append((r["study"], st, k))
        elif st == "trial":
            halving["pruned" if r["pruned"] else "completed"] += 1
            fam = A.family(r["cell"])
            nb = PR.ELEC_BLOCKS if fam == "elec" else 1
            sec[(fam, r["method"], r["arm"], "search")] += [r["sec"] / (len(r["vals"]) * nb)] * len(r["vals"])
            if any(v is None for v in r["vals"]):
                bad.append((r["study"], st, "val"))
    if not sec:
        raise SystemExit("no pilot runs found in " + a.root)
    fam_mean = collections.defaultdict(list)
    for (fam, m, arm, kind), v in sec.items():
        fam_mean[(fam, kind)] += v
    core = 0.0
    by_fam = collections.Counter()
    missing = set()
    for st in A.studies(a.suite):
        fam = A.family(st.cell)
        n = expected_runs(st)
        s_search = sec.get((fam, st.method, st.arm, "search")) or fam_mean.get((fam, "search"))
        s_final = sec.get((fam, st.method, st.arm, "final")) or fam_mean.get((fam, "final")) or s_search
        if not s_search:
            missing.add(fam)
            continue
        c = (n["search"] + n["sens"]) * statistics.mean(s_search) + n["final"] * statistics.mean(s_final)
        core += c
        by_fam[fam] += c
    print("seconds per training run in the pilot (search / final with diagnostics):")
    for fam in ("vertex3", "vertex12", "sp", "knapsack", "elec", "epfy", "epfm", "epfy6", "epfy24", "spx", "ff12", "ff12v"):
        for m in A.METHODS:
            s = [statistics.mean(v) for (f, mm, arm, k), v in sec.items() if f == fam and mm == m and k == "search"]
            fv = [statistics.mean(v) for (f, mm, arm, k), v in sec.items() if f == fam and mm == m and k == "final"]
            if s:
                print(f"  {fam:9s} {m}: {statistics.mean(s):6.2f} s / {statistics.mean(fv) if fv else float('nan'):6.2f} s")
    tot = sum(halving.values())
    if tot:
        print(f"successive halving in the pilot: {halving['completed']}/{tot} trials completed on 10 seeds "
              f"(the estimate assumes half)")
    print(f"\nfull protocol: {len(A.studies(a.suite))} studies, about {core / 3600:.0f} core-hours")
    for fam, c in sorted(by_fam.items(), key=lambda kv: -kv[1]):
        print(f"  {fam:9s} {c / 3600:7.1f} core-hours")
    wall = core * IMBALANCE / a.workers / 3600
    print(f"with {a.workers} workers: about {wall:.1f} hours ({wall / 24:.1f} days) of wall-clock time")
    if missing:
        print("no pilot timing for:", sorted(missing))
    print("\nchecks:", "all regrets finite" if not bad else f"{len(bad)} non-finite regrets, e.g. {bad[:3]}")
    base = [r for r in recs if r.get("stage") == "baseline"]
    print(f"least-squares baselines logged for {len({r['cell'] for r in base})} cells")
    # size of the exported file of the full protocol, from the pilot's records
    import gzip
    raw, n = collections.Counter(), collections.Counter()
    sample = []
    for r in recs:
        st = r.get("stage")
        if st in ("trial", "final", "sens"):
            line = json.dumps({k: v for k, v in r.items() if k not in ("cell", "method", "arm", "rep", "worker", "time")},
                              separators=(",", ":"))
            raw[st] += len(line)
            n[st] += 1
            sample.append(line)
    if sample:
        blob = "\n".join(sample).encode()
        ratio = len(gzip.compress(blob, 9)) / len(blob)
        sts = A.studies(a.suite)
        full = {"trial": sum(s.checkpoints[-1] for s in sts),
                "final": sum(expected_runs(s)["final"] for s in sts), "sens": sum(expected_runs(s)["sens"] for s in sts)}
        mb = sum(full[k] * raw[k] / n[k] for k in full if n[k]) * ratio / 1e6
        print(f"expected size of the exported results of the full protocol: about {mb:.0f} MB "
              f"(compression ratio {ratio:.2f} measured on the pilot)")


if __name__ == "__main__":
    main()
