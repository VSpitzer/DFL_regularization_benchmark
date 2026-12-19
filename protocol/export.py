"""Pack the results of a run into one small compressed file: everything the protocol's analysis needs, nothing else.

    python -m protocol.export [--root results/protocol] [--out results/protocol_results.jsonl.gz]

Output: a gzip-compressed JSON-lines file. The first line is a manifest (frozen protocol and its sha256, package
versions, machine, completeness: studies done, missing final runs). Then, deduplicated (a run interrupted and
redone appears once, the last record wins) and sorted:
  trial      one per TPE trial: study, trial number, parameters, per-seed validation regrets (selection seeds in
             order, 3 if pruned by successive halving), 3-seed mean, value (10-seed mean, completed trials),
             pruned, seconds, solver calls per update  -> TPE histories, best-so-far curves, budget comparisons
  final      one per study x checkpoint x fresh seed x block: trial chosen, validation and test regret, solver
             calls, seconds, diagnostics per logged epoch  -> every per-cell and pooled comparison, D1 / D2
  final_done / final_same   which trial each checkpoint (64, 128) selected; final_same: same trial as at 64
  sens       sensitivity curves: perturbation scale, seed, block, validation and test regret
  baseline   least-squares two-stage baseline per cell (and seed for the X-vertex MLP), per block
Study ids are "<cell>|<method>|<arm>|rep<r>"; the cell, method, arm and repetition are not repeated per record.
Not exported (not needed by the analysis): the Optuna sqlite files (db/), the queue (claims/, done/), the
workers' console output. load() reads the file back.
"""
import argparse
import glob
import gzip
import hashlib
import json
import os
import platform
import sys
import time

from . import arms as A
from . import seeds as S
from . import problems as PR

DROP = ("cell", "method", "arm", "rep", "worker", "time")


def _key(r):
    st = r["stage"]
    if st == "trial":
        return (st, r["study"], r["trial"])
    if st == "final":
        return (st, r["study"], r.get("checkpoint"), r["seed"], r["block"])
    if st in ("final_done", "final_same"):
        return (st, r["study"], r["checkpoint"])
    if st == "sens":
        return (st, r["study"], r["pert"], r["seed"], r["block"])
    if st == "baseline":
        return (st, r["cell"], r["block"], r.get("seed"))
    return None


def _versions():
    out = {"python": platform.python_version()}
    for mod in ("numpy", "torch", "optuna", "numba", "pandas"):
        try:
            out[mod] = __import__(mod).__version__
        except Exception:  # noqa: BLE001
            out[mod] = None
    return out


def export(root, out, suite="main"):
    recs = {}
    for f in sorted(glob.glob(os.path.join(root, "logs", "w*.jsonl"))):
        with open(f) as fh:
            for line in fh:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:            # a line cut by an interrupted worker
                    continue
                k = _key(r)
                if k is None:
                    continue
                if r["stage"] != "baseline":
                    for d in DROP:
                        r.pop(d, None)
                else:
                    r.pop("worker", None)
                    r.pop("time", None)
                recs[k] = r
    # completeness
    dd = os.path.join(root, "done")
    done = set(os.listdir(dd)) if os.path.isdir(dd) else set()
    hh = lambda s: hashlib.md5(s.encode()).hexdigest()
    sts = A.studies(suite)
    finals = {(k[1], k[2]) for k in recs if k[0] == "final"} | {(k[1], k[2]) for k in recs if k[0] == "final_same"}
    missing = [f"{s.id}@{c}" for s in sts for c in s.checkpoints if (s.id, c) not in finals]
    frozen_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                               "frozen_protocol.json" if suite == "main" else f"frozen_{suite}.json")
    frozen = json.load(open(frozen_path)) if os.path.exists(frozen_path) else None
    manifest = dict(stage="manifest", suite=suite, created=time.strftime("%Y-%m-%d %H:%M:%S"), root=os.path.abspath(root),
                    host=platform.node(), platform=platform.platform(), versions=_versions(),
                    frozen_sha256=open(frozen_path + ".sha256").read().strip() if frozen else None,
                    frozen_protocol=frozen, studies_total=len(sts), studies_done=sum(hh(s.id) in done for s in sts),
                    baselines_done=sum(hh(f"baseline|{c}") in done for c in A.SUITES[suite]),
                    final_checkpoints_missing=len(missing), missing_examples=missing[:20],
                    counts={st: sum(1 for k in recs if k[0] == st)
                            for st in ("trial", "final", "final_done", "final_same", "sens", "baseline")},
                    seeds=dict(select=list(S.SELECT_SEEDS), final=list(S.FINAL_SEEDS), sensitivity=list(S.SENS_SEEDS)),
                    elec_blocks=PR.ELEC_BLOCKS)
    order = {"baseline": 0, "trial": 1, "final_done": 2, "final_same": 3, "final": 4, "sens": 5}
    keys = sorted(recs, key=lambda k: (order[k[0]],) + tuple(str(x) for x in k[1:]))
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    tmp = out + ".tmp"
    with gzip.open(tmp, "wt", compresslevel=9) as f:
        f.write(json.dumps(manifest, separators=(",", ":")) + "\n")
        for k in keys:
            f.write(json.dumps(recs[k], separators=(",", ":")) + "\n")
    os.replace(tmp, out)
    return manifest, os.path.getsize(out)


def load(path):
    """(manifest, records) from an exported file; each record gets back cell, method, arm and rep."""
    with gzip.open(path, "rt") as f:
        manifest = json.loads(f.readline())
        recs = []
        for line in f:
            r = json.loads(line)
            if "study" in r:
                cell, method, arm, rep = r["study"].split("|")
                r.update(cell=cell, method=method, arm=arm, rep=int(rep[3:]))
            recs.append(r)
    return manifest, recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="", help="default results/protocol, or results/protocol_<suite>")
    ap.add_argument("--out", default="")
    ap.add_argument("--suite", default="main", choices=sorted(A.SUITES))
    a = ap.parse_args()
    a.root = a.root or os.path.join("results", "protocol" + ("" if a.suite == "main" else f"_{a.suite}"))
    out = a.out or os.path.join(os.path.dirname(os.path.abspath(a.root)), os.path.basename(os.path.abspath(a.root))
                                + "_results.jsonl.gz")
    m, size = export(a.root, out, a.suite)
    print(f"wrote {out} ({size / 1e6:.1f} MB)")
    print(f"studies done {m['studies_done']}/{m['studies_total']}, baselines {m['baselines_done']}/{len(A.SUITES[a.suite])}, "
          f"final checkpoints missing {m['final_checkpoints_missing']}")
    print("records:", m["counts"])


if __name__ == "__main__":
    main()
