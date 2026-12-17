"""Numerical check of the proposition on decision changes and on the variance of the DPO estimator.

(a) Three-vertex problem (b = 10, closed-form stability radius): decision-change probability p(t) against
    t = eta(theta) / epsilon, with the bounds Phi_bar(t) <= p <= P(||Z|| >= t) = exp(-t^2 / 2) (n = 2);
    trace of the covariance of one-sample estimators, uncorrected (c^T f(theta + eps Z)) Z / eps, with the control
    variate (c^T w) Z / eps, and normalized (c^T w / ||w||) Z / eps, against the floor n c0^2 / eps^2.
(b) Knapsack (q = 4, 32 items) and shortest path (q = 4, 40 edges): u = s * c / ||c|| * sqrt(m) for 64 training samples,
    epsilon = 1; decision-change probability and the traces of the covariances, uncorrected and with the control
    variate, against the floor m c0^2 / eps^2.
    python check_prop.py -> check_prop.json
"""
import json, os, sys
import numpy as np
from scipy.stats import norm
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(0)
out = {}

# ---------------------------------------------------------------- (a) three-vertex, minimization form
b = 10.0
Y = np.array([[np.cos(4 * np.pi / 3), np.sin(4 * np.pi / 3)], [1.0, 0.0],
              [b * np.cos(2 * np.pi / 3), b * np.sin(2 * np.pi / 3)]])        # A, B, C (C far)
# a true cost making A optimal (min c^T y) with B second and C worst: c = -(direction of A) rotated slightly towards B
wA = 4 * np.pi / 3 + 0.35
c = -np.array([np.cos(wA), np.sin(wA)])
f = lambda T: Y[np.argmin(T @ Y.T, axis=-1)]
theta_hat = c / np.linalg.norm(c)                                            # estimate in the direction of c
ys = f(theta_hat[None])[0]
eta_hat = min(theta_hat @ (y - ys) / np.linalg.norm(y - ys) for y in Y if not np.allclose(y, ys))
eps, N = 1.0, 400_000
rows = []
for t in np.geomspace(0.05, 4.0, 25):
    s = t * eps / eta_hat                                                    # ||theta|| giving eta(theta)/eps = t
    th = s * theta_hat
    Z = rng.standard_normal((N, 2))
    F = f(th[None] + eps * Z)
    y0 = f(th[None])[0]
    W = F - y0
    ch = np.any(np.abs(W) > 1e-12, axis=1)
    c0 = c @ y0
    a = W @ c
    nw = np.linalg.norm(W, axis=1)
    X = ((F @ c)[:, None] * Z) / eps
    Xcv = (a[:, None] * Z) / eps
    Xu = (np.where(nw > 0, a / np.maximum(nw, 1e-30), 0)[:, None] * Z) / eps
    tr = lambda M: float(M.var(axis=0).sum())
    rows.append({"t": float(t), "p": float(ch.mean()), "lower": float(norm.sf(t)), "upper": float(np.exp(-t * t / 2)),
                 "tr_orig": tr(X), "tr_cv": tr(Xcv), "tr_u": tr(Xu), "floor": float(2 * c0 ** 2 / eps ** 2),
                 "mu2": float((Xcv.mean(0) ** 2).sum())})
out["three_vertex"] = {"eta_hat": float(eta_hat), "c0_unit": float(c @ ys), "rows": rows}

# ---------------------------------------------------------------- (b) benchmarks
sys.path.insert(0, os.path.join(HERE, "..", "benchmarks"))
from pyepo_benchmark import make_problem
g = torch.Generator(); g.manual_seed(0)
for prob in ("knapsack", "sp"):
    (Xtr, Ctr, *_), solve = make_problem(prob, 4)
    C = torch.tensor(Ctr[:64], dtype=torch.float32); B, m = C.shape
    K = 400
    rr = []
    for s in (0.1, 0.3, 1, 3, 10, 30, 100):
        u = s * C / C.norm(dim=1, keepdim=True) * np.sqrt(m)
        Z = torch.randn((K, B, m), generator=g)
        Yp = solve((u.unsqueeze(0) + Z).reshape(-1, m)).reshape(K, B, m)
        y0 = solve(u)
        a_full = (Yp * C).sum(-1, keepdim=True)
        a_cv = ((Yp - y0) * C).sum(-1, keepdim=True)
        ch = (Yp != y0.unsqueeze(0)).any(-1).float().mean(0)                 # per sample
        tr_o = (a_full * Z).var(0).sum(-1)                                    # (B,) one-draw estimator, eps = 1
        tr_c = (a_cv * Z).var(0).sum(-1)
        floor = m * (y0 * C).sum(-1) ** 2
        rr.append({"s": s, "p": float(ch.mean()), "tr_orig_over_floor": float((tr_o / floor).median()),
                   "tr_cv_over_floor": float((tr_c / floor).median()), "ratio": float((tr_o / tr_c.clamp_min(1e-30)).median())})
        print(prob, rr[-1], flush=True)
    out[prob] = rr
json.dump(out, open(os.path.join(HERE, "check_prop.json"), "w"), indent=1)
for r in out["three_vertex"]["rows"][::3]:
    print({k: round(v, 4) for k, v in r.items()})
