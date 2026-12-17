"""Shortest-path and knapsack benchmarks of Section 6.2 (PyEPO data generator, exact solvers).

0/1 knapsack (maximisation) with 32 items, integer weights in {3, ..., 8} and a capacity of half the total
weight; shortest path on a 5 x 5 grid (40 edges, moves to the right and downwards). Costs are generated
from 5 standard Gaussian features by PyEPO's polynomial generator of degree q (Tang & Khalil, 2024;
Elmachtoub & Grigas, 2022),
    c_j = [((B x)_j / sqrt(5) + 3)^q / 3.5^q + 1] * U(0.5, 1.5),
B a fixed random binary matrix. Both problems are solved exactly by dynamic programming (numba).

Methods: SPO+ (perturbation alpha * theta - c), DBB (theta + beta * c / batch, with the 1/beta gradient),
DPO (Gaussian noise sigma, 5 samples). Regularizations (regularizers.py): shrinkage "rs", clipping "rc"
(absolute kappa), normalization "rn", L2 penalty "l2p" (lambda), and the per-sample radius variants
"rnd" (normalization to c times the norm of the sample's own perturbation) and "rsd" (shrinkage with
kappa_i = c * ||delta_i||), c = ``crad``, and "rnu" / "rsu", the same with ||delta_i|| taken at unit
perturbation intensity (alpha = beta = sigma = 1), and "rnud" / "rsud", the same with the DPO radius
taken along one direction (c instead of c sqrt(n)), and the clipping "rcu" / "rcud" with that radius; prefix "tn_" (or "tn" alone) trains on
normalized targets c * mean||c|| / ||c||, the regret being always computed with the true costs. Linear
model, Adam, 30 epochs, batches of 32; normalized regret on the validation and test sets, and the
decision-change rate Delta every five epochs ("hist").
"""
import math

import numba as nb
import numpy as np
import torch

from regularizers import regularize, effective_kappa, rel_l1, same_decision, perturbation_radius, RADIUS_MODES, UNIT_RADIUS_MODES, DIRECTION_MODES


# ----------------------------------------------------------------------------- data
def gen_knapsack(n, m=32, p=5, deg=1, ebar=0.5, seed=0):
    """PyEPO knapsack generator; returns features, item values (to maximise), weights, capacity."""
    rng = np.random.default_rng(seed)
    B = rng.binomial(1, 0.5, (m, p))
    X = rng.normal(0, 1, (n, p))
    C = ((X @ B.T) / np.sqrt(p) + 3) ** deg / 3.5 ** deg + 1
    C *= rng.uniform(1 - ebar, 1 + ebar, C.shape)
    w = rng.integers(3, 9, m)
    return X, C, w, int(w.sum() // 2)


def gen_sp(n, k=5, p=5, deg=1, ebar=0.5, seed=0):
    """PyEPO shortest-path generator; returns features and values = -costs (the code maximises)."""
    rng = np.random.default_rng(seed)
    d = 2 * k * (k - 1)
    B = rng.binomial(1, 0.5, (d, p))
    X = rng.normal(0, 1, (n, p))
    C = ((X @ B.T) / np.sqrt(p) + 3) ** deg / 3.5 ** deg + 1
    C *= rng.uniform(1 - ebar, 1 + ebar, C.shape)
    return X, -C


def make_problem(problem, deg, n=2250, grid=5):
    """Data set and exact solver of a problem.

    "sp", "knapsack": shortest path / knapsack of the article, degree q = deg, 1000 training, 250 validation and 1000
    test samples (the generator is seeded with the degree).
    "epfy_<MARKET>_L<L>": leveraged portfolio on real day-ahead electricity prices (epf.py; deg unused)."""
    if problem == "knapsack":
        X, C, w, cap = gen_knapsack(n, deg=deg, seed=deg)
        solve = Solver(w, cap)
    elif problem == "sp":
        # grid = 5: the article's 5 x 5 grid
        X, C = gen_sp(n, k=grid, deg=deg, seed=deg)
        solve = SPSolver(grid)
    elif problem.startswith("epfy_"):
        # EPF benchmark: last three years of a market, train on two, validation / test = alternating weeks of the third
        from epf import epf_year_problem
        return epf_year_problem(problem)
    else:
        raise ValueError(problem)
    return (X[:1000], C[:1000], X[1000:1250], C[1000:1250], X[1250:], C[1250:]), solve


# ----------------------------------------------------------------------------- solvers
@nb.njit(cache=True)
def _knap(v, w, cap, out):
    m = v.shape[0]
    best = np.zeros(cap + 1)
    take = np.zeros((m, cap + 1), dtype=np.bool_)
    for i in range(m):
        if v[i] <= 0:
            continue
        for c in range(cap, w[i] - 1, -1):
            cand = best[c - w[i]] + v[i]
            if cand > best[c]:
                best[c] = cand
                take[i, c] = True
    c = cap
    for i in range(m - 1, -1, -1):
        out[i] = 0.0
        if take[i, c]:
            out[i] = 1.0
            c -= w[i]


@nb.njit(parallel=True, cache=True)
def _knap_batch(V, w, cap, OUT):
    for b in nb.prange(V.shape[0]):
        _knap(V[b], w, cap, OUT[b])



@nb.njit(cache=True)
def _sp_grid(v, k, out):
    """Longest path for values v (= shortest path for costs -v) on a k x k grid, moves right/down.
    Edge order: right edges (i, j)->(i, j+1) at i*(k-1)+j, then down edges (i, j)->(i+1, j)
    at k*(k-1) + i*k + j."""
    nr = k * (k - 1)
    best = np.full((k, k), -np.inf)
    frm = np.zeros((k, k), dtype=np.int64)  # 0: from left, 1: from top
    best[0, 0] = 0.0
    for i in range(k):
        for j in range(k):
            if i == 0 and j == 0:
                continue
            b = -np.inf
            f = -1
            if j > 0:
                cand = best[i, j - 1] + v[i * (k - 1) + j - 1]
                if cand > b:
                    b, f = cand, 0
            if i > 0:
                cand = best[i - 1, j] + v[nr + (i - 1) * k + j]
                if cand > b:
                    b, f = cand, 1
            best[i, j] = b
            frm[i, j] = f
    for e in range(out.shape[0]):
        out[e] = 0.0
    i, j = k - 1, k - 1
    while i > 0 or j > 0:
        if frm[i, j] == 0:
            out[i * (k - 1) + j - 1] = 1.0
            j -= 1
        else:
            out[nr + (i - 1) * k + j] = 1.0
            i -= 1


@nb.njit(parallel=True, cache=True)
def _sp_batch(V, k, OUT):
    for b in nb.prange(V.shape[0]):
        _sp_grid(V[b], k, OUT[b])


class SPSolver:
    def __init__(self, k=5):
        self.k = k

    def __call__(self, V):
        Vn = np.ascontiguousarray(V.detach().cpu().numpy().astype(np.float64))
        out = np.empty_like(Vn)
        _sp_batch(Vn, self.k, out)
        return torch.from_numpy(out).float()



class Solver:
    def __init__(self, w, cap):
        self.w, self.cap = w.astype(np.int64), cap

    def __call__(self, V):
        Vn = np.ascontiguousarray(V.detach().cpu().numpy().astype(np.float64))
        out = np.empty_like(Vn)
        _knap_batch(Vn, self.w, self.cap, out)
        return torch.from_numpy(out).float()


class LeveragedPortfolioSolver:
    """Exact solver of the lot-based portfolio: K lots, each one distinct asset (weight 1/K) or a leveraged futures
    lot (notional L/K). A lot's value is r_i / K for an asset and L e / K for the futures: the optimum takes the top
    assets whose r_i exceeds L e (at most K) and fills the remaining lots with futures."""

    def __init__(self, m, K, L):
        self.m, self.K, self.L = m, K, L

    def __call__(self, V):
        Vn = V.detach().cpu().numpy().astype(np.float64)
        A, e = Vn[:, :self.m], Vn[:, self.m]
        order = np.argsort(-A, axis=1)[:, :self.K]
        top = np.take_along_axis(A, order, 1)
        take = top > (self.L * e)[:, None]
        Y = np.zeros_like(Vn)
        rows = np.repeat(np.arange(len(Vn)), self.K)
        Y[rows, order.ravel()] = take.ravel() / self.K
        Y[:, self.m] = self.L * (self.K - take.sum(1)) / self.K
        return torch.from_numpy(Y).float()


# ----------------------------------------------------------------------------- training
def _reg(th, reg, kappa, lam, ybar, proj=None):
    return regularize(th, reg, kappa, lam, ybar, proj=proj)


def regret(net, X, C, solve):
    with torch.no_grad():
        Ct = torch.tensor(C, dtype=torch.float32)
        y_hat = solve(net(torch.tensor(X, dtype=torch.float32)))
        y_opt = solve(Ct)
        if getattr(solve, "aggregate", False):
            # total regret over total optimal value (PyEPO's normalized regret): for weekly stock returns, where the
            # optimal value of a sample can be close to zero and per-sample ratios blow up
            return float(((y_opt - y_hat) * Ct).sum() / (y_opt * Ct).sum(1).abs().sum())
        return float((((y_opt - y_hat) * Ct).sum(1) / (y_opt * Ct).sum(1).abs()).mean())


def _gx(d, c, mode):
    """Transformation of the decision differences d (B, m) of SPO+ / DBB: 'u' d_i / ||d_i|| (edge length
    removed); 'c' d_i / ||d_i|| * |c_i . d_i| / ||c_i|| (unit edge weighted by the true regret of the mistake);
    zero differences stay zero; other modes: unchanged."""
    if mode not in ("u", "c"):
        return d
    n = d.norm(dim=1, keepdim=True)
    unit = torch.where(n > 0, d / n.clamp_min(1e-30), torch.zeros_like(d))
    if mode == "u":
        return unit
    return unit * (c * d).sum(1, keepdim=True).abs() / c.norm(dim=1, keepdim=True).clamp_min(1e-30)


def train(method, reg, Xtr, Ctr, Xva, Cva, Xte, Cte, solve, lr=0.1, epochs=30, bs=32, pert=1.0, kappa_rel=1.0,
          lam=0.1, n_samples=5, seed=0, diag_every=5, kappa_abs=None, crad=1.0, ft_epochs=0,
          ft_mode="frozen", ft_lr_factor=1.0, ft_global=None, diag_extra=False, model="linear", hidden=64,
          proj=None):
    """Train a linear model with the method and regularization `reg`; returns (test regret, val regret, hist).

    Fine-tuning suffixes (e.g. "rnu_ft", "tn_rsu_ft"): the regularization is used for the first
    epochs - ft_epochs epochs (ft_epochs = 5 by default with a suffix); target normalization, if any, is kept.
      _ft    ft_mode "frozen" (default): at the switch the norm N0_i = ||theta_i|| of every training sample is
             recorded; afterwards u_i = s_i theta_i with s_i = ||r(v_i)|| / ||v_i||, v_i of norm N0_i along theta_i
             (kappa_i per batch as before), no gradient through s_i: u_i = r(theta_i) at the switch, then its norm
             follows ||theta_i||; the gradient s_i g_i has no radial projection. Adam is kept.
             Other ft_mode: "plain" (r(theta) = theta), "reset" (new Adam state, learning rate lr * ft_lr_factor),
             "match" (as reset, linear layer rescaled so that the raw norm continues from the regularized one).
      _ftp   as _ft, the radial component of the gradient still projected out (ablation).
      _ftg   u_i = g_t N0_i s_i theta_i / ||theta_i||: norms held at their value at the switch, times a common
             factor g_t growing geometrically from 1 to ft_global (intervention: uniform growth, no radial gradient).
      _ftsg  u_i = (s_i N0_i) theta_i / sg(||theta_i||): norms fixed at their value at the switch, gradient
             (s_i N0_i / ||theta_i||) g_i with its radial component.
    Whole-training suffix:
      _sg    u_i = theta_i sg(||r(theta_i)|| / ||theta_i||): the forward value of r, the gradient without the radial
             projection of r's Jacobian.
    diag_extra: at epochs 25 and 30 also record, over 5 perturbations of 256 training samples drawn from a
    separate generator (training unchanged), for DPO: Delta, the rate of changed decisions, the relative cost gap
    (u.y(u) - u.y(u + delta)) / |u.y(u)|, the mean effective norm, and per sample the raw norm, correctness, regret
    and cost gap."""
    ft_project = False
    ft_growth = None
    ft_sg = False
    sg_all = False
    gmode = None
    for gm in ("_gab", "_gb", "_gu", "_gc"):   # transformation of the decision differences (see _gx / DPO below)
        if reg.endswith(gm):
            reg, gmode = reg[:-len(gm)], gm[2:]
            break
    if reg.endswith("_ftsg"):             # fine-tuning: norms fixed at their value at the switch, full gradient
        reg = reg[:-5]
        ft_epochs = ft_epochs or 5
        ft_sg = True
    elif reg.endswith("_sg"):             # whole training: forward r(theta), gradient without radial projection
        reg = reg[:-3]
        sg_all = True
    elif reg.endswith("_ftg"):              # intervention: uniform growth, radial gradient projected out
        reg = reg[:-4]
        ft_epochs = ft_epochs or 5
        ft_project = True
        ft_growth = float(ft_global)
    elif reg.endswith("_ftp"):              # ablation: frozen scale, radial gradient still projected out
        reg = reg[:-4]
        ft_epochs = ft_epochs or 5
        ft_project = True
    elif reg.endswith("_ft"):
        reg = reg[:-3]
        ft_epochs = ft_epochs or 5
    # prefix "p_": every norm the method relies on is ||P .||, P the projector onto the directions in which feasible
    # decisions differ (target normalization c / ||P c||, clipping theta min(1, kappa / ||P theta||)); needs proj
    P_np = None
    if reg.startswith("p_"):
        assert proj is not None, "variant p_...: pass the projector (projector.span_projector)"
        reg, P_np = reg[2:], np.asarray(proj, dtype=np.float64)
    P_t = None if P_np is None else torch.tensor(P_np, dtype=torch.float32)
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    if reg.startswith("tn"):
        # target normalization: train on c / ||c|| (||P c|| with p_), rescaled to the mean norm so that the
        # perturbation calibration (ybar) is unchanged; evaluation always uses the true costs
        nrm = np.linalg.norm(Ctr if P_np is None else Ctr @ P_np, axis=1, keepdims=True)
        Ctr = Ctr / nrm * nrm.mean()
        reg = {"tn": "none", "tn_rs": "rs", "tn_rn": "rn", "tn_rc": "rc", "tn_l2p": "l2p",
               "tn_rnd": "rnd", "tn_rsd": "rsd", "tn_rnu": "rnu", "tn_rsu": "rsu",
               "tn_rnud": "rnud", "tn_rsud": "rsud", "tn_rcu": "rcu", "tn_rcud": "rcud"}[reg]
    Xtr_t, Ctr_t = torch.tensor(Xtr, dtype=torch.float32), torch.tensor(Ctr, dtype=torch.float32)
    Str = solve(Ctr_t)
    n, m = Ctr.shape
    ybar = float(np.linalg.norm(Ctr, axis=1).mean())
    nu = {"DPO": pert * math.sqrt(m), "SPO": ybar / pert, "DBB": pert * ybar / bs}[method]
    # absolute kappa (as in the paper) if given, else kappa relative to the perturbation scale nu
    kappa = float(kappa_abs) if kappa_abs is not None else effective_kappa(1.0, kappa_rel, nu)

    reg_main = reg

    def kap(c, nb, reg=reg_main):
        """kappa for a batch of targets c: per-sample c_rad * ||delta_i|| for rnd / rsd, else the scalar.
        The DBB perturbation is beta * c / nb (nb: size of the batch it is applied to)."""
        if reg not in RADIUS_MODES:
            return kappa
        p_r = 1.0 if reg in UNIT_RADIUS_MODES else pert      # rnu / rsu: unit perturbation intensity
        return crad * perturbation_radius(method, c, p_r, m, dbb_scale=1.0 / nb,
                                          per_direction=reg in DIRECTION_MODES)
    def frozen_scale(th, N, c, nb):
        """s_i = ||r(v_i)|| / ||v_i||, v_i = N_i theta_i / ||theta_i|| (all the r used here are radial maps);
        no gradient."""
        with torch.no_grad():
            v = th / th.norm(dim=1, keepdim=True).clamp_min(1e-12) * N
            rv, _ = _reg(v, reg_main, kap(c, nb, reg_main), lam, ybar)
            return rv.norm(dim=1, keepdim=True) / N

    if model == "mlp":
        # neural model: two hidden ReLU layers (unbounded output, as the linear model)
        net = torch.nn.Sequential(torch.nn.Linear(Xtr.shape[1], hidden), torch.nn.ReLU(),
                                  torch.nn.Linear(hidden, hidden), torch.nn.ReLU(), torch.nn.Linear(hidden, m))
    else:
        net = torch.nn.Linear(Xtr.shape[1], m)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    hist = []
    g_extra = torch.Generator()
    g_extra.manual_seed(10_000 + seed)
    ft_steps_total = ft_epochs * ((n + bs - 1) // bs)
    ft_step = 0

    def growth():
        """common factor of the "_ftg" intervention at the current fine-tuning step"""
        if ft_growth is None:
            return 1.0
        return ft_growth ** (min(ft_step, ft_steps_total - 1) / max(ft_steps_total - 1, 1))
    for ep in range(epochs):
        reg = "none" if ep >= epochs - ft_epochs else reg_main      # fine-tuning phase: no regularization
        if ft_epochs and ep == epochs - ft_epochs and ft_mode == "frozen":
            with torch.no_grad():
                N0 = net(Xtr_t).norm(dim=1, keepdim=True).clamp_min(1e-12)   # (n, 1), frozen norms
        if ft_epochs and ep == epochs - ft_epochs and ft_mode in ("reset", "match"):
            if ft_mode == "match":
                with torch.no_grad():
                    th = net(Xtr_t)
                    u, _ = _reg(th, reg_main, kap(Ctr_t, bs, reg_main), lam, ybar)
                    scale = (u.norm(dim=1).mean() / th.norm(dim=1).mean()).item()
                    net.weight.mul_(scale)
                    net.bias.mul_(scale)
            opt = torch.optim.Adam(net.parameters(), lr=lr * ft_lr_factor)
        frozen = bool(ft_epochs) and ep >= epochs - ft_epochs and ft_mode == "frozen"
        perm = torch.randperm(n, generator=g)
        for k in range(0, n, bs):
            idx = perm[k:k + bs]
            x, c, s = Xtr_t[idx], Ctr_t[idx], Str[idx]
            th = net(x)
            if frozen and ft_sg:
                # u_i = (s_i N0_i) theta_i / sg(||theta_i||): norm fixed, gradient (s_i N0_i / ||theta_i||) g_i
                u = th / th.norm(dim=1, keepdim=True).detach().clamp_min(1e-12) * N0[idx] \
                    * frozen_scale(th, N0[idx], c, len(idx))
                pen = 0.0
            elif frozen and ft_growth is not None:
                # exact: each norm held at its frozen value N0_i s_i, times the common factor; the gradient
                # through th / ||th|| has no radial component
                u = th / th.norm(dim=1, keepdim=True).clamp_min(1e-12) * N0[idx] \
                    * frozen_scale(th, N0[idx], c, len(idx)) * growth()
                pen = 0.0
                ft_step += 1
            elif frozen:
                if ft_project:
                    # same forward value; backward (I - th_hat th_hat^T) g, as through r of the regularized phase
                    t_hat = th.detach() / th.detach().norm(dim=1, keepdim=True).clamp_min(1e-12)
                    d = th - th.detach()
                    th = th.detach() + d - t_hat * (d * t_hat).sum(1, keepdim=True)
                u, pen = th * frozen_scale(th, N0[idx], c, len(idx)) * growth(), 0.0
                ft_step += 1
            elif sg_all and reg != "none":
                # same forward value as r(theta) (radial maps), scale without gradient
                with torch.no_grad():
                    rv, _ = _reg(th, reg, kap(c, len(idx), reg), lam, ybar, proj=P_t)
                    sc = rv.norm(dim=1, keepdim=True) / th.norm(dim=1, keepdim=True).clamp_min(1e-12)
                u, pen = th * sc, 0.0
            else:
                u, pen = _reg(th, reg, kap(c, len(idx), reg), lam, ybar, proj=P_t)
            if method == "SPO":
                # maximisation c^T y == minimisation with costs -c and prediction -u; the SPO+
                # subgradient w.r.t. u is then solve(alpha*u - c) - y*(c)
                grad = _gx(solve(pert * u.detach() - c) - s, c, gmode)
                loss = (u * grad).sum() / len(idx) + pen
            elif method == "DBB":
                y_hat = solve(u.detach())
                y_pert = solve(u.detach() + pert * c / len(idx))
                ghat = _gx((y_pert - y_hat) / pert, c, gmode)        # ascent direction for the regret reduction
                loss = -(u * ghat).sum() / len(idx) + pen
            else:  # DPO, Gaussian noise; gradient E[y(u + sigma Z) Z^T] c  (no 1/sigma, as in the repo)
                Z = torch.randn((n_samples,) + tuple(u.shape), generator=g)
                if gmode == "ab":                                    # antithetic draws (same random stream)
                    Z = torch.cat([Z, -Z], 0)
                Y = solve((u.detach().unsqueeze(0) + pert * Z).reshape(-1, m)).reshape(len(Z), len(idx), m)
                if gmode in ("b", "ab", "u"):
                    # control variate y*(u): E[Z] = 0, same expectation; 'u': each difference over its length
                    W = Y - solve(u.detach()).unsqueeze(0)
                    sc = (W * c.unsqueeze(0)).sum(-1, keepdim=True)
                    if gmode == "u":
                        nw = W.norm(dim=-1, keepdim=True)
                        sc = torch.where(nw > 0, sc / nw.clamp_min(1e-30), torch.zeros_like(sc))
                    gu = (sc * Z).mean(0)
                else:
                    # c^T dE[y]/du with dE[y]/du ~ mean_s Y_s Z_s^T, computed as mean_s (c.Y_s) Z_s
                    # (same quantity, O(m) instead of O(m^2) memory/time)
                    gu = ((Y * c.unsqueeze(0)).sum(-1, keepdim=True) * Z).mean(0)
                loss = -(u * gu).sum() / len(idx) + pen
            opt.zero_grad()
            loss.backward()
            opt.step()
        if (ep + 1) % diag_every == 0 or ep == 0:
            with torch.no_grad():
                th = net(Xtr_t[:256])
                if frozen and ft_sg:
                    u = th / th.norm(dim=1, keepdim=True).clamp_min(1e-12) * N0[:256] \
                        * frozen_scale(th, N0[:256], Ctr_t[:256], bs)
                elif frozen and ft_growth is not None:
                    u = th / th.norm(dim=1, keepdim=True).clamp_min(1e-12) * N0[:256] \
                        * frozen_scale(th, N0[:256], Ctr_t[:256], bs) * ft_growth
                elif frozen:
                    u = th * frozen_scale(th, N0[:256], Ctr_t[:256], bs)
                else:
                    u, _ = _reg(th, reg, kap(Ctr_t[:256], bs, reg), lam, ybar, proj=P_t)
                base = solve(u)
                if method == "DPO":
                    pc = u + pert * torch.randn(u.shape, generator=g)
                elif method == "DBB":
                    pc = u + pert * Ctr_t[:256] / bs
                else:
                    pc = pert * u - Ctr_t[:256]
                d = rel_l1(solve(pc), base).mean().item()
                hist.append({"epoch": ep + 1, "norm": th.norm(dim=1).mean().item(), "dist_same": d,
                             "pnorm": (th if P_t is None else th @ P_t).norm(dim=1).mean().item(),
                             **({"reg_on": reg != "none"} if ft_epochs else {})})
                if diag_extra and (ep + 1) in (epochs - 5, epochs) and method == "DPO":
                    dl1, chg, gap = [], [], []
                    ub = (u * base).sum(1)
                    for _ in range(5):
                        yp = solve(u + pert * torch.randn(u.shape, generator=g_extra))
                        dl1.append(rel_l1(yp, base))
                        chg.append((~same_decision(yp, base)).float())
                        gap.append((ub - (u * yp).sum(1)) / ub.abs().clamp_min(1e-12))
                    hist[-1].update({
                        "delta5": torch.stack(dl1).mean().item(), "change_rate": torch.stack(chg).mean().item(),
                        "cost_gap": torch.stack(gap).mean().item(),
                        "u_norm": u.norm(dim=1).mean().item(),
                        "norms_i": [round(v, 4) for v in th.norm(dim=1).tolist()],
                        "correct_i": same_decision(base, Str[:256]).int().tolist(),
                        "regret_i": [round(v, 5) for v in (((Ctr_t[:256] * (Str[:256] - base)).sum(1)).abs()
                                                           / (Ctr_t[:256] * Str[:256]).sum(1).abs().clamp_min(1e-12)).tolist()],
                        "gap_i": [round(v, 5) for v in torch.stack(gap).mean(0).tolist()]})
    return regret(net, Xte, Cte, solve), regret(net, Xva, Cva, solve), hist




def two_stage(Xtr, Ctr, Xte, Cte, solve):
    """Least-squares two-stage baseline: affine regression of the costs, then optimization."""
    A = np.c_[Xtr, np.ones(len(Xtr))]
    W = np.linalg.lstsq(A, Ctr, rcond=None)[0]

    class _LS(torch.nn.Module):
        def forward(self, x):
            return torch.cat([x, torch.ones(len(x), 1)], 1) @ torch.tensor(W, dtype=torch.float32)
    return regret(_LS(), Xte, Cte, solve)
