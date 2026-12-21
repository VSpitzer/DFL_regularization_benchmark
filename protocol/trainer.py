"""One training run of the protocol: train_run(prob, block, method, opts, lr, pert, seed) -> dict.

Methods (maximisation, model output theta, estimate fed to the layer u = r(theta)):
  SPO+  per-sample direction d_i = y*(pert u_i - c_i) - y*(c_i), loss mean_i u_i . d_i
  DBB   d_i = (y*(u_i + pert c_i / B') - y*(u_i)) / pert (B' = B on the benchmarks, 1 on X-vertex),
        loss -mean_i u_i . d_i
  DPO   Gaussian perturbations, n_samples draws: g_i = mean_s (c_i . Y_si) Z_si, loss -mean_i u_i . g_i
        (benchmarks/pyepo_benchmark.train and three_vertex/Trainer/PO_models_rebuttal.py compute the same).
Options (opts):
  tn     target normalization: train on c / ||c|| * mean ||c|| (regret always on the true costs)
  clip   clipping r^c with kappa = KAPPA (protocol/arms.py), or kappa_rel * mean training cost norm if given
  fix    "none"; "normalize" (A2: SPO+/DBB d_i / ||d_i||; DPO control variate y*(u) and each difference over its
         length); "cv" (A4, DPO: control variate only); "rescale" (C1: SPO+/DBB d_i / mean of the nonzero ||d_j||
         of the batch; DPO control variate, s / mean of the nonzero ||W|| of the batch); "weighted" (A2w, DBB
         only: d_i / ||d_i|| * |c_i . d_i| / ||c_i||)
  ref    ""; "rn" (C2: normalization r^n); "l2p" (C2: L2 penalty lam ||theta||^2 / mean||c||); "geom" (C3, SPO+:
         geometric-margin loss of Proposition H.6, direction (y^ - y*) / ||y^ - y*||, y^ maximizing
         N(y) / ||y - y*||, N(y) = (pert u - c).(y - y*), over y with N > 0: exact enumeration on finite sets,
         else the shifted-cost ascent of Proposition H.7, at most GEOM_STEPS extra solver calls)
  extra_sample  DPO standard with n_samples + 1 draws (matches the extra call of the fix)
Solver calls per update (per sample) are counted. Diagnostics (diag=True): see diagnostics().
"""
import math
import time

import numpy as np
import torch

from protocol import arms as A
from protocol.seeds import DIAG_SUBSET_SEED

import regularizers as R   # benchmarks/regularizers.py (protocol.problems puts benchmarks/ on the path)

N_SAMPLES = 5
GEOM_STEPS = 5
DIAG_EPOCHS = (1, 2, 3, 4, 5, 10, 15, 20, 25, 30)
DIAG_N = 256
DIAG_VAR_DRAWS = 10


def _t(a):
    return None if a is None else torch.tensor(a)


class _Counter:
    def __init__(self, solve):
        self.solve, self.rows = solve, 0

    def __call__(self, V, Aux):
        self.rows += V.shape[0]
        return self.solve(V, Aux)


def _reg_mode(opts):
    if opts.get("ref") in ("rn", "l2p"):
        return opts["ref"]
    return "rc" if opts.get("clip") else "none"


def _unit(d):
    n = d.norm(dim=-1, keepdim=True)
    return torch.where(n > 0, d / n.clamp_min(1e-30), torch.zeros_like(d))


def _rescale(d):
    n = d.norm(dim=-1)
    nz = n > 0
    return d / n[nz].mean() if bool(nz.any()) else d


def _fix_dir(d, fix, c=None):
    if fix == "normalize":
        return _unit(d)
    if fix == "weighted":          # A2w: unit difference weighted by its true regret |c . d| / ||c||
        return _unit(d) * (c * d).sum(-1, keepdim=True).abs() / c.norm(dim=-1, keepdim=True).clamp_min(1e-30)
    if fix == "rescale":
        return _rescale(d)
    return d


def regret(prob, net, X, C, Aux):
    with torch.no_grad():
        Xt, Ct = torch.tensor(X, dtype=torch.float32), torch.tensor(C, dtype=torch.float32)
        At = _t(Aux)
        yh = prob.solve(net(Xt), At)
        yo = prob.solve(Ct, At)
        num = ((yo - yh) * Ct).sum(1)
        den = (yo * Ct).sum(1).abs()
        if prob.regret_mode == "aggregate":
            return float(num.sum() / den.sum().clamp_min(1e-12))
        return float((num / den.clamp_min(1e-12)).mean())


def make_net(prob, p, m):
    if prob.model == "mlp10":
        return torch.nn.Sequential(torch.nn.Linear(p, 10), torch.nn.ReLU(), torch.nn.Linear(10, m))
    return torch.nn.Linear(p, m)


def geom_direction(prob, v0, s, Aux):
    """C3: per-sample (y^ - s) / ||y^ - s||, y^ maximizing N(y) / ||y - s|| over N(y) = v0.(y - s) > 0 (zero row if
    no such y). v0 = pert u - c (maximisation form of u = alpha theta - theta_bar)."""
    B = v0.shape[0]
    if prob.enum is not None:
        Y = prob.enum(Aux if Aux is not None else B)                       # (B, K, m)
        D = Y - s.unsqueeze(1)
        N = (D * v0.unsqueeze(1)).sum(-1)
        Q = D.norm(dim=-1)
        ratio = torch.where((N > 0) & (Q > 0), N / Q.clamp_min(1e-30), torch.full_like(N, -1.0))
        k = ratio.argmax(1)
        ok = ratio.gather(1, k[:, None]).squeeze(1) > 0
        d = D[torch.arange(B), k]
        return torch.where(ok[:, None], _unit(d), torch.zeros_like(d)), 0
    # binary sets: ascent heuristic of Proposition H.7 (shifted-cost solver calls)
    y = prob.solve(v0, Aux)
    calls = 1
    D = y - s
    N = (D * v0).sum(1)
    Q = D.norm(dim=1)
    best_d, best_r = D.clone(), torch.where((N > 0) & (Q > 0), N / Q.clamp_min(1e-30), torch.full_like(N, -1.0))
    shift = 1.0 - 2.0 * s
    for _ in range(GEOM_STEPS):
        active = best_r > 0
        if not bool(active.any()):
            break
        q = best_d.norm(dim=1).clamp_min(1e-30)
        tau = torch.where(active, best_r / (2 * q), torch.zeros_like(best_r))
        y = prob.solve(v0 - tau[:, None] * shift, Aux)
        calls += 1
        D = y - s
        N = (D * v0).sum(1)
        Q = D.norm(dim=1)
        r = torch.where((N > 0) & (Q > 0), N / Q.clamp_min(1e-30), torch.full_like(N, -1.0))
        better = r > best_r + 1e-12
        if not bool(better.any()):
            break
        best_d = torch.where(better[:, None], D, best_d)
        best_r = torch.where(better, r, best_r)
    d = torch.where((best_r > 0)[:, None], _unit(best_d), torch.zeros_like(best_d))
    return d, calls


def directions(prob, method, opts, u, c, s, Aux, pert, n_samples, g, B_div):
    """Per-sample gradient field at u (loss = sign * mean_i u_i . G_i). Returns (G, sign, solve calls per sample,
    extras for the diagnostics)."""
    fix = opts.get("fix", "none")
    ud = u.detach()
    if method == "SPO":
        if opts.get("ref") == "geom":
            d, k = geom_direction(prob, pert * ud - c, s, Aux)
            return d, 1.0, None
        d = prob.solve(pert * ud - c, Aux) - s
        return _fix_dir(d, fix), 1.0, {"w": d}
    if method == "DBB":
        yh = prob.solve(ud, Aux)
        yp = prob.solve(ud + pert * c / B_div, Aux)
        d = (yp - yh) / pert
        return _fix_dir(d, fix, c), -1.0, {"w": yp - yh}
    ns = n_samples + (1 if opts.get("extra_sample") else 0)
    B, m = ud.shape
    Z = torch.randn((ns, B, m), generator=g)
    Arep = None if Aux is None else Aux.repeat(ns)
    Y = prob.solve((ud.unsqueeze(0) + pert * Z).reshape(-1, m), Arep).reshape(ns, B, m)
    if fix in ("cv", "normalize", "rescale"):
        W = Y - prob.solve(ud, Aux).unsqueeze(0)
        sc = (W * c.unsqueeze(0)).sum(-1, keepdim=True)
        nw = W.norm(dim=-1, keepdim=True)
        if fix == "normalize":
            sc = torch.where(nw > 0, sc / nw.clamp_min(1e-30), torch.zeros_like(sc))
        elif fix == "rescale":
            nz = nw > 0
            sc = sc / nw[nz].mean() if bool(nz.any()) else sc
        return (sc * Z).mean(0), -1.0, {"W": W}
    return ((Y * c.unsqueeze(0)).sum(-1, keepdim=True) * Z).mean(0), -1.0, {"Y": Y}


def train_run(prob, block, method, opts, lr, pert, seed, lam=0.0, epochs=A.EPOCHS, n_samples=N_SAMPLES, diag=False):
    t0 = time.time()
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    Ctr = np.asarray(block.Ctr, dtype=np.float64)
    if opts.get("tn"):
        nrm = np.linalg.norm(Ctr, axis=1, keepdims=True)
        Ctr = Ctr / np.maximum(nrm, 1e-12) * nrm.mean()
    Xtr_t = torch.tensor(block.Xtr, dtype=torch.float32)
    Ctr_t = torch.tensor(Ctr, dtype=torch.float32)
    Atr_t = _t(block.Atr)
    Str = prob.solve(Ctr_t, Atr_t)
    n, m = Ctr_t.shape
    ybar = float(Ctr_t.norm(dim=1).mean())
    kappa = _kappa(opts, ybar)
    net = make_net(prob, Xtr_t.shape[1], m)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.2, patience=2, min_lr=1e-6) \
        if prob.scheduler else None
    mode = _reg_mode(opts)
    solve_count = _Counter(prob.solve)
    cprob = _Proxy(prob, solve_count)
    diag_idx = None
    hist = []
    if diag:
        rng = np.random.default_rng(DIAG_SUBSET_SEED)
        diag_idx = torch.tensor(np.sort(rng.permutation(n)[:min(DIAG_N, n)]))
    samples_seen = 0
    for ep in range(epochs):
        order = torch.randperm(n, generator=g) if prob.shuffle else torch.arange(n)
        for k in range(0, n, prob.bs):
            idx = order[k:k + prob.bs]
            x, c, s = Xtr_t[idx], Ctr_t[idx], Str[idx]
            Aux = None if Atr_t is None else Atr_t[idx]
            th = net(x)
            u, pen = R.regularize(th, mode, kappa, lam, ybar)
            B_div = len(idx) if prob.dbb_div_batch else 1
            G, sign, _ = directions(cprob, method, opts, u, c, s, Aux, pert, n_samples, g, B_div)
            loss = sign * (u * G).sum() / len(idx) + pen
            opt.zero_grad()
            loss.backward()
            opt.step()
            samples_seen += len(idx)
        if sched is not None:
            sched.step(regret(prob, net, block.Xva, block.Cva, block.Ava))
        if diag and (ep + 1) in DIAG_EPOCHS:
            hist.append(dict(epoch=ep + 1, **diagnostics(prob, net, method, opts, Xtr_t[diag_idx], Ctr_t[diag_idx],
                                                          Str[diag_idx], None if Atr_t is None else Atr_t[diag_idx],
                                                          mode, lam, ybar, pert, n_samples, seed, ep)))
    out = dict(val=regret(prob, net, block.Xva, block.Cva, block.Ava),
               test=regret(prob, net, block.Xte, block.Cte, block.Ate),
               calls_per_update=solve_count.rows / max(samples_seen, 1), sec=time.time() - t0)
    if diag:
        out["diag"] = hist
    return out


class _Proxy:
    """The problem with its solver replaced by the counting one (training updates only)."""

    def __init__(self, prob, solve):
        self.__dict__.update(prob.__dict__)
        self.solve = solve


# ----------------------------------------------------------------------------- diagnostics (protocol section 4)
def _stats(x):
    x = x[torch.isfinite(x)]
    if x.numel() == 0:
        return None
    q = torch.quantile(x, torch.tensor([0.1, 0.5, 0.9]))
    mean = float(x.mean())
    return dict(mean=mean, cv=float(x.std(unbiased=False) / mean) if mean > 0 else None,
                q10=float(q[0]), q50=float(q[1]), q90=float(q[2]),
                ratio=float(x.max() / x.min()) if float(x.min()) > 0 else None, n=int(x.numel()))


def _kappa(opts, ybar):
    """Clipping radius: KAPPA, or kappa_rel * ybar (mean training cost norm) for the KAPPA_ARMS."""
    return float(opts["kappa_rel"]) * ybar if opts.get("kappa_rel") is not None else A.KAPPA


def _param_grad(net, X, G, sign, mode, lam, ybar, kappa=A.KAPPA):
    net.zero_grad()
    th = net(X)
    u, pen = R.regularize(th, mode, kappa, lam, ybar)
    (sign * (u * G).sum() / len(X) + pen).backward()
    return torch.cat([p.grad.reshape(-1).clone() for p in net.parameters()])


def eta(prob, u, Aux):
    """Exact stability radius on finite sets: min over y != y*(u) of u.(y* - y) / ||y* - y||."""
    Y = prob.enum(Aux if Aux is not None else len(u))
    sc = (Y * u.unsqueeze(1)).sum(-1)
    k = sc.argmax(1)
    ys = Y[torch.arange(len(u)), k]
    D = ys.unsqueeze(1) - Y
    nD = D.norm(dim=-1)
    val = (D * u.unsqueeze(1)).sum(-1) / nD.clamp_min(1e-30)
    val = torch.where(nD > 1e-9, val, torch.full_like(val, float("inf")))
    return val.min(1).values


def diagnostics(prob, net, method, opts, X, C, S, Aux, mode, lam, ybar, pert, n_samples, seed, ep):
    """On the fixed diagnostic subset: scale (||theta||, stability ratio, Delta overall and conditional on a wrong
    decision), length distortion of the decision differences ||w||, gradient (norm of the parameter gradient of the
    arm and of the standard method, fraction of zero terms, cosine between the standard and the fixed direction),
    DPO estimator variance with and without the control variate."""
    gd = torch.Generator().manual_seed(DIAG_SUBSET_SEED + 1000 * seed + ep)
    with torch.no_grad():
        th = net(X)
        u, _ = R.regularize(th, mode, _kappa(opts, ybar), lam, ybar)
        yh = prob.solve(u, Aux)
        wrong = ~R.same_decision(yh, S)
        B_div = prob.bs if prob.dbb_div_batch else 1
        if method == "SPO":
            yp = prob.solve(pert * u - C, Aux)
            w = yp - S
            base_change = yp
        elif method == "DBB":
            yp = prob.solve(u + pert * C / B_div, Aux)
            w = yp - yh
            base_change = yp
        else:
            Z = torch.randn((n_samples,) + tuple(u.shape), generator=gd)
            Arep = None if Aux is None else Aux.repeat(n_samples)
            Yd = prob.solve((u.unsqueeze(0) + pert * Z).reshape(-1, u.shape[1]), Arep).reshape(n_samples, *u.shape)
            w = (Yd - yh.unsqueeze(0)).reshape(-1, u.shape[1])
            base_change = Yd[0]
        change = ~R.same_decision(base_change, yh)
        dl1 = R.rel_l1(base_change, yh)
        nw = w.norm(dim=-1)
        out = dict(theta_norm=float(th.norm(dim=1).mean()), theta_norm_med=float(th.norm(dim=1).median()),
                   u_norm=float(u.norm(dim=1).mean()), wrong=float(wrong.float().mean()),
                   delta=float(change.float().mean()),
                   delta_cond=float(change[wrong].float().mean()) if bool(wrong.any()) else None,
                   delta_l1=float(dl1.mean()),
                   delta_l1_cond=float(dl1[wrong].mean()) if bool(wrong.any()) else None,
                   w_len=_stats(nw[nw > 0]), w_zero=float((nw == 0).float().mean()))
        if prob.enum is not None:
            e = eta(prob, u, Aux)
            radius = R.perturbation_radius(method, C, pert, C.shape[1], dbb_scale=1.0 / B_div).reshape(-1)
            rho = radius / e.clamp_min(1e-30)
            fin = torch.isfinite(rho) & (e > 0)
            out["rho"] = dict(median=float(rho[fin].median()) if bool(fin.any()) else None,
                              frac_below_1=float((rho[fin] < 1).float().mean()) if bool(fin.any()) else None)
    # gradient: the arm's field and the standard field, as parameter gradients
    std_opts = dict(opts, fix="none", ref="" if opts.get("ref") == "geom" else opts.get("ref", ""))
    with torch.no_grad():
        G_arm, sign, _ = directions(prob, method, opts, u, C, S, Aux, pert, n_samples,
                                    torch.Generator().manual_seed(DIAG_SUBSET_SEED + 7 + ep), prob.bs if prob.dbb_div_batch else 1)
        G_std, _, _ = directions(prob, method, std_opts, u, C, S, Aux, pert, n_samples,
                                 torch.Generator().manual_seed(DIAG_SUBSET_SEED + 7 + ep), prob.bs if prob.dbb_div_batch else 1)
    pa = _param_grad(net, X, G_arm, sign, mode, lam, ybar, _kappa(opts, ybar))
    ps = _param_grad(net, X, G_std, sign, mode, lam, ybar, _kappa(opts, ybar))
    net.zero_grad()
    out["grad"] = dict(norm=float(pa.norm()), norm_std=float(ps.norm()),
                       zero_frac=float((G_arm.norm(dim=-1) == 0).float().mean()),
                       cos_std=float(torch.dot(pa, ps) / (pa.norm() * ps.norm()).clamp_min(1e-30)))
    if method == "DPO":
        with torch.no_grad():
            est = {"plain": [], "cv": []}
            for r in range(DIAG_VAR_DRAWS):
                gg = torch.Generator().manual_seed(DIAG_SUBSET_SEED + 100 + r)
                est["plain"].append(directions(prob, method, dict(fix="none"), u, C, S, Aux, pert, n_samples, gg, 1)[0])
                gg = torch.Generator().manual_seed(DIAG_SUBSET_SEED + 100 + r)
                est["cv"].append(directions(prob, method, dict(fix="cv"), u, C, S, Aux, pert, n_samples, gg, 1)[0])
            v = {k: float(torch.stack(e).var(0, unbiased=True).sum(-1).mean()) for k, e in est.items()}
        out["dpo_var"] = dict(plain=v["plain"], cv=v["cv"], ratio=v["cv"] / v["plain"] if v["plain"] > 0 else None)
    return out


# ----------------------------------------------------------------------------- least-squares two-stage baseline
def two_stage_linear(prob, block):
    """Affine least squares on the training costs, then optimization (test and validation regret)."""
    Xa = np.c_[block.Xtr, np.ones(len(block.Xtr))]
    W = np.linalg.lstsq(Xa, block.Ctr, rcond=None)[0]

    class _LS(torch.nn.Module):
        def forward(self, x):
            return torch.cat([x, torch.ones(len(x), 1)], 1) @ torch.tensor(W, dtype=torch.float32)
    net = _LS()
    return dict(val=regret(prob, net, block.Xva, block.Cva, block.Ava), test=regret(prob, net, block.Xte, block.Cte, block.Ate))


def two_stage_mlp(prob, block, lr, seed, epochs=A.EPOCHS):
    """X-vertex: the same MLP trained on the mean squared error of the costs (Adam, same batches and scheduler)."""
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    Xtr, Ctr = torch.tensor(block.Xtr, dtype=torch.float32), torch.tensor(block.Ctr, dtype=torch.float32)
    net = make_net(prob, Xtr.shape[1], Ctr.shape[1])
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.2, patience=2, min_lr=1e-6) \
        if prob.scheduler else None
    n = len(Xtr)
    for ep in range(epochs):
        order = torch.randperm(n, generator=g) if prob.shuffle else torch.arange(n)
        for k in range(0, n, prob.bs):
            idx = order[k:k + prob.bs]
            loss = ((net(Xtr[idx]) - Ctr[idx]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        if sched is not None:
            sched.step(regret(prob, net, block.Xva, block.Cva, block.Ava))
    return dict(val=regret(prob, net, block.Xva, block.Cva, block.Ava), test=regret(prob, net, block.Xte, block.Cte, block.Ate))
