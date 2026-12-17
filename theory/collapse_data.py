"""Delta (decision-change rate) against the scale ratio ||theta|| / ||delta|| for every standard-method run of the
article benchmarks (results/*_pert5: no regularization, with and without target normalization, five perturbation
scales, three learning rates, five degrees, ten seeds), at the epochs recorded (1, 5, ..., 30).
||delta||: SPO ||c|| / alpha (perturbation alpha u - c = alpha (u - c / alpha)), DBB beta ||c|| / B (B = 32),
DPO epsilon sqrt(m) (Gaussian), with ||c|| the mean norm of the true costs of the training set.
    python collapse_data.py  -> collapse.csv
"""
import gzip, json, sys, os
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "benchmarks"))
from pyepo_benchmark import make_problem
HERE = os.path.dirname(os.path.abspath(__file__))
rows = []
for p in ("sp", "knapsack"):
    ybar = {}
    for q in (1, 2, 4, 6, 8):
        (Xtr, Ctr, *_), _ = make_problem(p, q)
        ybar[q] = float(np.linalg.norm(Ctr, axis=1).mean()); m = Ctr.shape[1]
    for line in gzip.open(os.path.join(HERE, "..", "benchmarks", "results", f"{p}_pert5.jsonl.gz"), "rt"):
        r = json.loads(line)
        if r["reg"] not in ("none", "tn"):
            continue
        a, M, q = r["pert"], r["method"], r["deg"]
        dn = {"SPO": ybar[q] / a, "DBB": a * ybar[q] / 32, "DPO": a * np.sqrt(m)}[M]
        for h in r["hist"]:
            rows.append((p, M, q, a, r["lr"], r["reg"], r["seed"], h["epoch"], h["norm"] / dn, h["dist_same"]))
import csv
with open(os.path.join(HERE, "collapse.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["problem", "method", "deg", "pert", "lr", "reg", "seed", "epoch", "ratio", "delta"])
    w.writerows(rows)
print(len(rows))
