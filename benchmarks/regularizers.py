"""Cost regularizations and training diagnostics (shrinkage, clipping, normalization, L2 penalty).

The same file is used by three_vertex/ (Trainer/regularizers.py) and benchmarks/, so that each folder
stays standalone. The experiments of the article use none, rs, rc, rn and l2p, with an absolute kappa.

Regularizations r(theta) applied to the predicted cost vector theta = h_v(x)
before it enters a DFL method (``mode``):

    none   theta                                    (standard method)
    rn     theta / ||theta||                        (normalization, Sahoo et al. 2022)
    rs     theta / (1 + ||theta|| / kappa)          (shrinkage, the paper's r_s)
    rc     theta * min(1, kappa / ||theta||)        (hard norm clipping)
    l2p    theta, plus a penalty  lam * ||theta||^2 / ybar  on the loss
    rsg    theta / sg(1 + ||theta|| / kappa)        (shrinkage, stop-gradient on the scale)
    rng    theta / sg(||theta||)                    (normalization, stop-gradient on the scale)
    rnd    kappa_i * theta / ||theta||              (normalization to the norm of the sample's own
                                                     perturbation: kappa_i = c * ||delta_i||)
    rsd    theta / (1 + ||theta|| / kappa_i)        (shrinkage with the same per-sample radius)
    rnu    as rnd, kappa_i = c * ||delta_i|| at unit perturbation intensity (alpha = beta = sigma = 1)
    rsu    as rsd, with that radius
    rnud   as rnu, with the DPO radius taken along one direction: c * sigma instead of c * sigma * sqrt(n)
    rsud   as rsu, idem (SPO and DBB: identical to rnu / rsu)
    rcu    theta * min(1, kappa_i / ||theta||)      (clipping onto the ball of radius kappa_i, the radius at
                                                     unit perturbation intensity, as rnu / rsu)
    rcud   as rcu, DPO radius along one direction (SPO and DBB: identical to rcu)

For rnd / rsd, ``kappa`` is a tensor of shape (B, 1) (or a scalar) holding, for every sample, c times
the norm of the perturbation the method applies to that sample (``perturbation_radius``):

    DPO   ||delta_i|| = sigma * sqrt(n)              (expected norm of sigma * Z, the same for all samples)
    SPO   ||delta_i|| = ||theta_bar_i|| / alpha      (alpha * theta is perturbed by -theta_bar)
    DBB   ||delta_i|| = beta * ||theta_bar_i|| * s   (theta is perturbed by beta * theta_bar * s, s = 1 or
                                                     1 / batch_size depending on the DBB layer)

with theta_bar_i the target the method sees (normalized if target normalization is used).  By Lemma 4.1,
eta(r) <= ||r|| and eta(delta) <= ||delta||, so ||r(theta)|| = ||delta|| gives rho_eta >= 1 and
xi_eta >= 1 for every sample (rnd, c = 1); rsd only guarantees ||r(theta)|| < c ||delta||, i.e. rho_eta > 1
for c <= 1.  The radius is a constant of the sample (no gradient flows through it).

rnu / rsu leave the perturbation hyperparameter out of the radius: kappa_i = c ||theta_bar_i|| (SPO),
c ||theta_bar_i|| s (DBB), c sqrt(n) (DPO), so that alpha / beta / sigma keep setting the intensity of the
perturbation relative to the cost (||r|| / ||delta_i|| = c alpha for SPO, c / beta for DBB, c / sigma for DPO
with rnu), whereas with rnd it cancels.

For DPO, ||sigma Z|| ~ sigma sqrt(n), but the reach of sigma Z towards any one facet is a single N(0, sigma^2)
draw: rnud / rsud use the per-direction scale sigma (unit intensity: kappa_i = c), so that r^n_{delta,1}
is r^n of the article and the ratio ||r|| / sigma = c / sigma is measured along one direction.

sg(.) is the stop-gradient (detach).  By positive scaling invariance,
f(r(theta) + delta) = f(theta + s(theta) * delta) where s(theta) is the scale
divided out, so ``rsg`` and ``rng`` are exactly *sample-dependent perturbation
scaling*: the perturbation is multiplied by (1 + ||theta||/kappa), resp.
||theta||, with no other change to the gradient (the Jacobian of r reduces to
I / s).  ``rs``/``rn`` differ from them only through the full Jacobian of r,
which also damps the radial component of the gradient.  Comparing rs vs rsg
and rn vs rng therefore isolates that effect.

kappa can be given in absolute terms (``kappa``) or relative to the scale of
the method's perturbation (``kappa_rel``): kappa = kappa_rel * nu, with

    DPO   nu = sigma * sqrt(n)            (norm of the noise sigma * d)
    SPO   nu = ybar / alpha               (the cost alpha*theta is perturbed by -theta_bar)
    DBB   nu = lambda * ybar * scale_dbb  (the cost theta is perturbed by lambda*theta_bar*scale_dbb)

where ybar is the mean norm of the true training cost vectors, n their
dimension, and scale_dbb is 1 or 1/batch_size depending on how the problem's
DBB layer uses the incoming gradient.  kappa_rel is dimensionless, so the same
grid can be used on every problem.

Diagnostics (``DiagMixin``), recorded once per epoch in ``self.diag_history``:

    norm_raw_*     mean/median/min/max of ||theta|| over the epoch's training batches
    norm_used_mean mean of ||r(theta)||
    radial_push    mean over training samples of  -<g, theta> / (||g|| ||theta||),
                   g the loss gradient w.r.t. the raw network output theta: > 0 means
                   that a gradient step increases ||theta|| (norm-inflating incentive)
    p_same         Monte-Carlo estimate of P[f(r(theta) + delta) = f(r(theta))]:
                   the perturbation leaves the decision unchanged (rho_eta regime < 1)
    p_noise        estimate of P[f(r(theta) + delta) = f(delta)]: the decision is the
                   one of the perturbation alone (xi_eta regime < 1)
    dist_same      mean relative L1 distance |f(r+delta) - f(r)|_1 / (|f(r+delta)|_1 + |f(r)|_1)
                   in [0, 1]: a graded version of 1 - p_same, informative when decisions are
                   large (e.g. a 72-hour plan) and exact equality is rare
    dist_noise     the same between f(r(theta) + delta) and f(delta)
    frac_wrong     fraction of the probed samples whose decision f(r(theta)) differs from
                   the optimal decision f(theta_bar), i.e. those with positive regret
    p_same_wrong, dist_same_wrong
                   p_same / dist_same restricted to those samples: a perturbation that
                   leaves a *wrong* decision unchanged gives no descent direction where
                   one is needed (p_same alone is also high on correctly decided samples,
                   where an unchanged decision is harmless)

p_same / p_noise are measured on the first ``diag_n`` samples of each of the
first ``diag_batches`` training batches of each epoch, with the method's own perturbation.  They need
only calls to the exact solver, so they are available on every problem,
including those where the stability radius has no closed form.
"""
from __future__ import annotations

import math
from typing import Callable, Optional

import numpy as np
import torch

REG_MODES = ("none", "rn", "rs", "rc", "l2p", "rsg", "rng", "rnd", "rsd", "rnu", "rsu", "rnud", "rsud", "rcu", "rcud")
RADIUS_MODES = ("rnd", "rsd", "rnu", "rsu", "rnud", "rsud", "rcu", "rcud")
UNIT_RADIUS_MODES = ("rnu", "rsu", "rnud", "rsud", "rcu", "rcud")   # radius taken at unit perturbation intensity
DIRECTION_MODES = ("rnud", "rsud", "rcud")   # DPO radius along one direction (no sqrt(n))


def effective_kappa(kappa: float, kappa_rel: Optional[float], nu: float) -> float:
    """kappa_rel * nu if kappa_rel is given, else the absolute kappa."""
    if kappa_rel is None:
        return float(kappa)
    return float(kappa_rel) * float(nu)


def perturbation_radius(method: str, target: torch.Tensor, pert: float, n_dim: int,
                        dbb_scale: float = 1.0, per_direction: bool = False) -> torch.Tensor:
    """Norm ||delta_i|| of the perturbation applied by ``method`` to each sample, shape (B, 1) (or (1,)).

    target: the (possibly normalized) true cost vectors seen by the method, shape (B, n) or (n,).
    pert:   alpha (SPO), beta (DBB) or sigma (DPO).
    """
    t = target if target.dim() > 1 else target.unsqueeze(0)
    tn = t.detach().norm(dim=-1, keepdim=True)
    if method == "SPO":
        out = tn / float(pert)
    elif method == "DBB":
        out = float(pert) * float(dbb_scale) * tn
    elif method == "DPO":
        out = torch.full_like(tn, float(pert) * (1.0 if per_direction else math.sqrt(n_dim)))
    else:
        raise ValueError(method)
    return out if target.dim() > 1 else out.squeeze(0)


def regularize(y_hat: torch.Tensor, mode: str, kappa=1.0, lam: float = 0.0,
               ybar: float = 1.0, eps: float = 1e-12, proj=None):
    """Return (r(y_hat), penalty).  y_hat has shape (B, n) or (n,).

    kappa is a float, or for the per-sample modes (rnd, rsd, and rs / rc if wanted) a tensor
    broadcastable to (B, 1)."""
    if mode not in REG_MODES:
        raise ValueError(f"unknown regularization {mode!r}, expected one of {REG_MODES}")
    squeeze = y_hat.dim() == 1
    y = y_hat.unsqueeze(0) if squeeze else y_hat
    if torch.is_tensor(kappa):
        kappa = kappa.detach().to(y.dtype)
        kappa = kappa.reshape(-1, 1) if kappa.dim() <= 1 and kappa.numel() == y.shape[0] else kappa
        kappa = kappa.clamp_min(eps)
    elif mode in RADIUS_MODES:
        kappa = max(float(kappa), eps)
    # proj: orthogonal projector onto the directions in which feasible decisions differ (symmetric n x n);
    # the norms then measure only the part of the cost the decisions depend on, ||P y||
    norms = (y if proj is None else y @ proj).norm(dim=-1, keepdim=True).clamp_min(eps)
    penalty = y.new_zeros(())
    if mode == "none":
        out = y
    elif mode == "rn":
        out = y / norms
    elif mode == "rng":
        out = y / norms.detach()
    elif mode == "rs":
        out = y / (1.0 + norms / kappa)
    elif mode == "rsg":
        out = y / (1.0 + norms / kappa).detach()
    elif mode in ("rc", "rcu", "rcud"):
        out = y * torch.clamp(kappa / norms, max=1.0)
    elif mode in ("rnd", "rnu", "rnud"):
        out = y * (kappa / norms)
    elif mode in ("rsd", "rsu", "rsud"):
        out = y / (1.0 + norms / kappa)
    elif mode == "l2p":
        out = y
        penalty = lam * (norms.squeeze(-1) ** 2).mean() / max(ybar, eps)
    return (out.squeeze(0) if squeeze else out), penalty


def rel_l1(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Row-wise relative L1 distance in [0, 1] between decision vectors."""
    den = a.abs().sum(-1) + b.abs().sum(-1)
    return torch.where(den > 0, (a - b).abs().sum(-1) / den.clamp_min(1e-12), torch.zeros_like(den))


def same_decision(a: torch.Tensor, b: torch.Tensor, atol: float = 1e-6) -> torch.Tensor:
    """Row-wise equality of decision vectors, shape (B,) bool."""
    return (a - b).abs().amax(dim=-1) <= atol * (1.0 + b.abs().amax(dim=-1))


class DiagMixin:
    """Per-epoch diagnostics.  Call ``_diag_init`` in __init__, ``_diag_track``
    in training_step on the raw output, and ``_diag_perturb`` on the first batch."""

    def _diag_init(self, diag: bool = True, diag_n: int = 32, diag_mc: int = 5, diag_seed: int = 12345,
                   diag_batches: int = 1):
        self.diag = bool(diag)
        self.diag_n = int(diag_n)
        self.diag_batches = int(diag_batches)
        self.diag_mc = int(diag_mc)
        self.diag_history = []
        self._diag_gen = torch.Generator()
        self._diag_gen.manual_seed(int(diag_seed))
        self._diag_reset()

    def _diag_reset(self):
        self._d_norm_raw = []
        self._d_norm_used = []
        self._d_radial = []
        self._d_same = []
        self._d_noise = []
        self._d_dsame = []
        self._d_dnoise = []
        self._d_wrong = []
        self._d_same_w = []
        self._d_dsame_w = []

    # -- hooks ------------------------------------------------------------
    def on_train_epoch_start(self):
        if getattr(self, "diag", False):
            self._diag_reset()

    def on_train_epoch_end(self):
        if not getattr(self, "diag", False):
            return
        rec = {"epoch": int(self.current_epoch)}
        if self._d_norm_raw:
            nr = np.concatenate(self._d_norm_raw)
            rec.update(norm_raw_mean=float(nr.mean()), norm_raw_median=float(np.median(nr)),
                       norm_raw_min=float(nr.min()), norm_raw_max=float(nr.max()))
        if self._d_norm_used:
            rec["norm_used_mean"] = float(np.concatenate(self._d_norm_used).mean())
        if self._d_radial:
            rec["radial_push"] = float(np.concatenate(self._d_radial).mean())
        if self._d_same:
            rec["p_same"] = float(np.mean(self._d_same))
        if self._d_noise:
            rec["p_noise"] = float(np.mean(self._d_noise))
        if self._d_dsame:
            rec["dist_same"] = float(np.mean(self._d_dsame))
        if self._d_dnoise:
            rec["dist_noise"] = float(np.mean(self._d_dnoise))
        if self._d_wrong:
            rec["frac_wrong"] = float(np.mean(self._d_wrong))
        if self._d_same_w:
            rec["p_same_wrong"] = float(np.mean(self._d_same_w))
            rec["dist_same_wrong"] = float(np.mean(self._d_dsame_w))
        self.diag_history.append(rec)
        for k, v in rec.items():
            if k != "epoch":
                self.log("diag_" + k, v, on_step=False, on_epoch=True)

    # -- collection -------------------------------------------------------
    def _diag_track(self, y_hat: torch.Tensor, y_used: torch.Tensor):
        """Record norms and register the radial-push hook on the raw output."""
        if not getattr(self, "diag", False):
            return
        y2 = y_hat if y_hat.dim() > 1 else y_hat.unsqueeze(0)
        u2 = y_used if y_used.dim() > 1 else y_used.unsqueeze(0)
        self._d_norm_raw.append(y2.detach().norm(dim=-1).cpu().numpy())
        self._d_norm_used.append(u2.detach().norm(dim=-1).cpu().numpy())
        if y_hat.requires_grad:
            theta = y2.detach()

            def _hook(g, theta=theta):
                g2 = g if g.dim() > 1 else g.unsqueeze(0)
                num = -(g2 * theta).sum(-1)
                den = g2.norm(dim=-1) * theta.norm(dim=-1)
                ok = den > 0
                if ok.any():
                    self._d_radial.append((num[ok] / den[ok]).detach().cpu().numpy())
                return g

            y_hat.register_hook(_hook)

    def _diag_perturb(self, batch_idx: int, y_used: torch.Tensor,
                      solve: Callable[[torch.Tensor, slice], torch.Tensor],
                      perturbed: Callable[[torch.Tensor, slice, torch.Generator], torch.Tensor],
                      noise_only: Callable[[torch.Tensor, slice], torch.Tensor],
                      n_draws: int, true_dec: Optional[torch.Tensor] = None):
        """Estimate p_same and p_noise on the first diag_n samples of the first diag_batches batches.

        solve(costs, idx)          -> decisions for the samples ``idx`` of the batch
        perturbed(u, idx, gen)     -> the perturbed costs the method feeds the solver
        noise_only(pert_minus_u, idx) -> the costs whose decision is f(delta)
        true_dec                   optimal decisions f(theta_bar) of the batch (optional)
        """
        if not getattr(self, "diag", False) or batch_idx >= self.diag_batches:
            return
        with torch.no_grad():
            u2 = y_used.detach() if y_used.dim() > 1 else y_used.detach().unsqueeze(0)
            n = min(self.diag_n, u2.shape[0])
            idx = slice(0, n)
            u = u2[idx]
            base = solve(u, idx)
            wrong = None
            if true_dec is not None:
                wrong = rel_l1(base, true_dec[idx].detach().to(base.dtype)) > 1e-6
                self._d_wrong.extend(wrong.float().tolist())
            for _ in range(n_draws):
                pc = perturbed(u, idx, self._diag_gen)
                dec = solve(pc, idx)
                self._d_same.extend(same_decision(dec, base).float().tolist())
                self._d_dsame.extend(rel_l1(dec, base).tolist())
                if wrong is not None and wrong.any():
                    self._d_same_w.extend(same_decision(dec, base)[wrong].float().tolist())
                    self._d_dsame_w.extend(rel_l1(dec, base)[wrong].tolist())
                dn = solve(noise_only(pc - u, idx), idx)
                self._d_noise.extend(same_decision(dec, dn).float().tolist())
                self._d_dnoise.extend(rel_l1(dec, dn).tolist())


def dump_diag(path: str, model, explicit: dict, seed: int, **extra):
    """Append one JSON line per epoch of ``model.diag_history`` to ``path``."""
    import json
    import os
    hist = getattr(model, "diag_history", None)
    if not hist:
        return
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    params = {k: (v if isinstance(v, (int, float, str, bool)) or v is None else str(v))
              for k, v in explicit.items()}
    with open(path, "a") as f:
        for rec in hist:
            f.write(json.dumps({**params, **extra, "seed": int(seed), **rec}) + "\n")
