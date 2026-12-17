"""SPO / DBB / DPO with cost regularization for the three-vertex problem (Section 6.1).

Each method has one generic class, parameterised by the regularization mode (see
Trainer/regularizers.py), and named subclasses, one per variant of the article:

    {M}_std   standard method                    {M}_tn    standard method, normalized targets
    {M}_rs    shrinkage r^s                      {M}_tnrs  shrinkage, normalized targets
    {M}_rc    clipping r^c                       {M}_tnrc  clipping, normalized targets
    {M}_rn2   normalization r^n                  {M}_tnrn  normalization, normalized targets
    {M}_l2p   L2 penalty lam * ||theta||^2/ybar  {M}_tnl2p L2 penalty, normalized targets

    {M}_rnd   normalization to c * ||delta_i||    {M}_tnrnd  the same, normalized targets
    {M}_rsd   shrinkage, kappa_i = c * ||delta_i|| {M}_tnrsd  the same, normalized targets
    {M}_rnu, {M}_rsu (and tn): as rnd / rsd, ||delta_i|| at unit perturbation intensity
    {M}_rnud, {M}_rsud (and tn): as rnu / rsu, DPO radius along one direction (c instead of c sqrt(n))
    {M}_rcu, {M}_rcud (and tn): clipping onto the ball of that radius (unit intensity; rcud: DPO along one direction)

with M in {SPO, DBB, DPO}; kappa (absolute), lam and crad (the constant c of the per-sample radius
variants, default 1) are passed as keyword arguments. ||delta_i|| is the norm of the perturbation the
method applies to sample i (regularizers.perturbation_radius): ||theta_bar_i|| / alpha for SPO,
lambda_val * ||theta_bar_i|| for DBB (this DBB layer perturbs by lambda_val * y_true), sigma * sqrt(n)
for DPO. With normalized
targets, the model is trained on c / ||c|| * ybar (ybar: mean norm of the training costs) and evaluated
on the true costs. The training steps mirror the classes of PO_models.py, with the cost fed to the
perturbation replaced by ``regularize``. The variants rsg / rng (stop-gradient on the scale) are not
used in the article.
"""
import math

import numpy as np
import torch
from torch import nn

from Trainer.PO_models import baseline_mse, log_cost_norm
from Trainer.utils import regret_fn, abs_regret_fn, batch_solve
from Trainer.diff_layer import SPOlayer, DBBlayer
from Trainer.regularizers import regularize, effective_kappa, DiagMixin, perturbation_radius, RADIUS_MODES, UNIT_RADIUS_MODES, \
    DIRECTION_MODES
from DPO import perturbations


class _RegBase(DiagMixin, baseline_mse):
    reg_mode = "none"
    target_norm = False  # tn variants: train on c / ||c|| * ybar (validation/test on true costs)
    sg_scale = False     # _sg variants: forward r(theta), stop-gradient on the scale ||r(theta)|| / ||theta||
    grad_mode = None     # _g* variants: transformation of the decision differences (gradient at u), see _GradXform

    def __init__(self, solver, lr=1e-1, seed=0, scheduler=False, kappa=1., kappa_rel=None,
                 lam=0., y_norm_mean=1., n_dim=2, diag=True, diag_n=32, diag_mc=5, diag_batches=1, reg=None,
                 crad=1., ft_epochs=0, **kwd):
        super().__init__(solver, lr, seed, scheduler)
        self.reg = reg or self.reg_mode
        # fine-tuning: for the last ft_epochs epochs u_i = s_i theta_i, s_i frozen (see reg_apply)
        self.ft_epochs = int(ft_epochs)
        self._N0 = {}
        self.lam = float(lam)
        self.crad = float(crad)
        self.ybar = float(y_norm_mean)
        self.n_dim = int(n_dim)
        self._kappa_abs = float(kappa)
        self._kappa_rel = None if kappa_rel is None else float(kappa_rel)
        self._diag_init(diag, diag_n, diag_mc, diag_batches=diag_batches)

    def _set_kappa(self, nu):
        self.kappa_eff = effective_kappa(self._kappa_abs, self._kappa_rel, nu)

    def _tn(self, y):
        if not self.target_norm:
            return y
        return y / y.norm(dim=-1, keepdim=True).clamp_min(1e-12) * self.ybar

    def kappa_for(self, y):
        """Scalar kappa, or for rnd / rsd the per-sample radius c * ||delta_i|| (y: targets the method sees)."""
        if self.reg not in RADIUS_MODES:
            return self.kappa_eff
        p_r = 1.0 if self.reg in UNIT_RADIUS_MODES else self.pert_value   # rnu / rsu: unit intensity
        return self.crad * perturbation_radius(self.method_name, y, p_r, self.n_dim,
                                               per_direction=self.reg in DIRECTION_MODES)

    def on_train_epoch_start(self):
        """At the switch to fine-tuning, restore the initial learning rate and restart the plateau scheduler
        (it has usually cut the rate to ~1e-6 by then); Adam's moments are kept."""
        sup = getattr(super(), "on_train_epoch_start", None)
        if sup is not None:
            sup()
        if self.ft_epochs > 0 and self.current_epoch == self.trainer.max_epochs - self.ft_epochs:
            for opt in self.trainer.optimizers:
                for group in opt.param_groups:
                    group["lr"] = self.lr
            for cfg in self.trainer.lr_scheduler_configs:
                sch = cfg.scheduler
                if isinstance(sch, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    sch.best = sch.mode_worse
                    sch.num_bad_epochs = 0
                    sch.cooldown_counter = 0
                    sch._last_lr = [self.lr for _ in sch.optimizer.param_groups]

    def _in_ft(self):
        return (self.ft_epochs > 0 and self._trainer is not None
                and self.current_epoch >= self.trainer.max_epochs - self.ft_epochs)

    def reg_apply(self, y_hat, y=None, batch_idx=None):
        """r(y_hat). During fine-tuning (training batches only; the learning rate is restored at the switch, see
        on_train_epoch_start), u_i = s_i y_hat_i with s_i = ||r(v_i)|| / ||v_i||,
        v_i along y_hat_i with the norm ||y_hat_i|| recorded at the sample's first fine-tuning step (the training
        loader is not shuffled, so a sample is identified by its batch index and position); no gradient
        through s_i, so u_i = r(y_hat_i) at that step and its norm drifts with ||y_hat_i|| afterwards."""
        if self.sg_scale:
            # stop-gradient on the scale for the whole training: forward r(y_hat) (all the r used are radial
            # maps), gradient s_i g_i without the radial projection of the Jacobian of r
            with torch.no_grad():
                rv, _ = regularize(y_hat, self.reg, self.kappa_for(y), self.lam, self.ybar)
                sc = rv.norm(dim=-1, keepdim=True) / y_hat.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            return y_hat * sc, 0.0
        if batch_idx is not None and self._in_ft():
            kap = self.kappa_for(y)
            if batch_idx not in self._N0:
                self._N0[batch_idx] = y_hat.detach().norm(dim=-1, keepdim=True).clamp_min(1e-12)
            N = self._N0[batch_idx]
            with torch.no_grad():
                v = y_hat.detach() / y_hat.detach().norm(dim=-1, keepdim=True).clamp_min(1e-12) * N
                rv, _ = regularize(v, self.reg, kap, self.lam, self.ybar)
                sc = rv.norm(dim=-1, keepdim=True) / N
            return y_hat * sc, 0.0
        return regularize(y_hat, self.reg, self.kappa_for(y), self.lam, self.ybar)

    def _solve_idx(self, m):
        return lambda c, idx: batch_solve(self.solver, c, m[idx])

    def _log_val(self, y_hat, y, sol, m, val_loss):
        val_regret = regret_fn(self.solver, y_hat, y, sol, m)
        abs_val_loss = abs_regret_fn(self.solver, y_hat, y, sol, m)
        mseloss = nn.MSELoss(reduction='mean')(y_hat, y)
        self.log("val_loss", val_loss, prog_bar=True, on_step=False, on_epoch=True, )
        self.log("val_regret", val_regret, prog_bar=True, on_step=False, on_epoch=True, )
        self.log("val_mse", mseloss, prog_bar=True, on_step=False, on_epoch=True, )
        self.log("val_abs_regret", abs_val_loss, prog_bar=True, on_step=False, on_epoch=True, )
        return {"val_loss": val_loss, "val_regret": val_regret}


# ----------------------------------------------------------------------------- SPO
class _GradXform(torch.autograd.Function):
    """Identity on u; the backward rewrites the gradient at u, which for SPO+ and DBB is the decision difference
    d_i of each sample (the layers ignore grad_output):
      'u': d_i / ||d_i||                          (edge length removed)
      'c': d_i / ||d_i|| * |ybar_i . d_i| / ||ybar_i||  (unit edge, weighted by the true regret of the mistake)
    zero differences stay zero."""

    @staticmethod
    def forward(ctx, u, y, mode):
        ctx.save_for_backward(y)
        ctx.mode = mode
        return u.clone()

    @staticmethod
    def backward(ctx, g):
        y, = ctx.saved_tensors
        n = g.norm(dim=-1, keepdim=True)
        unit = torch.where(n > 0, g / n.clamp_min(1e-30), torch.zeros_like(g))
        if ctx.mode == "u":
            return unit, None, None
        w = (y * g).sum(-1, keepdim=True).abs() / y.norm(dim=-1, keepdim=True).clamp_min(1e-30)
        return unit * w, None, None


def _gx(model, u, y):
    return _GradXform.apply(u, y, model.grad_mode) if model.grad_mode in ("u", "c") else u


class SPO_reg(_RegBase):
    def __init__(self, solver, lr=1e-1, alpha=2, seed=0, scheduler=False, **kwd):
        super().__init__(solver, lr, seed, scheduler, **kwd)
        self.alpha = float(alpha)
        self.method_name, self.pert_value = "SPO", self.alpha
        self.layer = SPOlayer(solver, alpha=alpha)
        self._set_kappa(self.ybar / self.alpha)

    def training_step(self, batch, batch_idx):
        x, y, sol, m = batch
        y = self._tn(y)
        y_hat = self(x).squeeze()
        log_cost_norm(self, y_hat)
        train_regret = regret_fn(self.solver, y_hat, y, sol, m)
        u, pen = self.reg_apply(y_hat, y, batch_idx)
        self._diag_track(y_hat, u)
        # SPOlayer returns a sum over the batch: the penalty (a batch mean) is scaled to match
        loss = self.layer(_gx(self, u, y), y, sol, m) + pen * len(y)
        self._diag_perturb(batch_idx, u, self._solve_idx(m),
                           lambda uu, idx, g: self.alpha * uu - y[idx],
                           lambda d, idx: -y[idx], 1, true_dec=sol)
        self.log("train_loss", loss, prog_bar=True, on_step=False, on_epoch=True, )
        self.log("train_regret", train_regret, prog_bar=True, on_step=False, on_epoch=True, )
        return loss

    def validation_step(self, batch, batch_idx):
        x, y, sol, m = batch
        y_hat = self(x).squeeze()
        u, _ = self.reg_apply(y_hat, y)
        return self._log_val(y_hat, y, sol, m, self.layer(u, y, sol, m))


# ----------------------------------------------------------------------------- DBB
class DBB_reg(_RegBase):
    def __init__(self, solver, lr=1e-1, lambda_val=1., seed=0, scheduler=False, **kwd):
        super().__init__(solver, lr, seed, scheduler, **kwd)
        self.lambda_val = float(lambda_val)
        self.method_name, self.pert_value = "DBB", self.lambda_val
        self.layer = DBBlayer(solver, lambda_val=lambda_val)
        # DBBlayer here perturbs y_hat by lambda_val * y_true (it ignores grad_output)
        self._set_kappa(self.lambda_val * self.ybar)

    def training_step(self, batch, batch_idx):
        x, y, sol, m = batch
        y = self._tn(y)
        y_hat = self(x).squeeze()
        log_cost_norm(self, y_hat)
        train_regret = regret_fn(self.solver, y_hat, y, sol, m)
        u, pen = self.reg_apply(y_hat, y, batch_idx)
        self._diag_track(y_hat, u)
        sol_hat = self.layer(_gx(self, u, y), y, sol, m)
        loss = ((sol - sol_hat) * y).sum(-1).mean() + pen
        self._diag_perturb(batch_idx, u, self._solve_idx(m),
                           lambda uu, idx, g: uu + self.lambda_val * y[idx],
                           lambda d, idx: y[idx], 1, true_dec=sol)
        self.log("train_loss", loss, prog_bar=True, on_step=False, on_epoch=True, )
        self.log("train_regret", train_regret, prog_bar=True, on_step=False, on_epoch=True, )
        return loss

    def validation_step(self, batch, batch_idx):
        x, y, sol, m = batch
        y_hat = self(x).squeeze()
        u, _ = self.reg_apply(y_hat, y)
        sol_hat = self.layer(u, y, sol, m)
        return self._log_val(y_hat, y, sol, m, ((sol - sol_hat) * y).sum(-1).mean())


# ----------------------------------------------------------------------------- DPO
class _PerturbedBatch(torch.autograd.Function):
    """E_Z[y*(u_i + sigma Z_i)] for a batch, with the gradient of DPO/perturbations.py (Gaussian noise, no
    1 / sigma): g_i = mean_n Z_ni (Y_ni . dy_i). Z: (N, B, D) drawn by the caller."""

    @staticmethod
    def forward(ctx, u, Z, sigma, solver, m):
        N, B, D = Z.shape
        P = u.detach().unsqueeze(0) + sigma * Z                       # (N, B, D)
        mm = m.reshape(1, B).expand(N, B).reshape(-1)
        Y = batch_solve(solver, P.reshape(-1, D), mm).reshape(N, B, D)
        ctx.save_for_backward(Y, Z)
        return torch.mean(Y, dim=0)

    @staticmethod
    def backward(ctx, dy):
        Y, Z = ctx.saved_tensors
        g = torch.einsum('nbd,nb->bd', Z, torch.einsum('nbd,bd->nb', Y, dy))
        g /= Z.shape[0]
        return g, None, None, None, None


class _PerturbedBatchG(torch.autograd.Function):
    """As _PerturbedBatch, with the decision differences made explicit in the backward:
    g_i = mean_n Z_ni s_ni, s_ni = (Y_ni - Y0_i) . dy_i, Y0_i = y*(u_i) (a control variate: E[Z] = 0, so the
    expectation is unchanged); mode 'u' divides s_ni by ||Y_ni - Y0_i|| (edge length removed). Antithetic draws
    are passed by the caller as Z = [Z; -Z]."""

    @staticmethod
    def forward(ctx, u, Z, sigma, solver, m, mode):
        N, B, D = Z.shape
        P = u.detach().unsqueeze(0) + sigma * Z
        mm = m.reshape(1, B).expand(N, B).reshape(-1)
        Y = batch_solve(solver, P.reshape(-1, D), mm).reshape(N, B, D)
        Y0 = batch_solve(solver, u.detach(), m.reshape(-1))
        ctx.save_for_backward(Y, Y0, Z)
        ctx.mode = mode
        return torch.mean(Y, dim=0)

    @staticmethod
    def backward(ctx, dy):
        Y, Y0, Z = ctx.saved_tensors
        W = Y - Y0.unsqueeze(0)
        sc = torch.einsum('nbd,bd->nb', W, dy)
        if "u" in ctx.mode:
            n = W.norm(dim=-1)
            sc = torch.where(n > 0, sc / n.clamp_min(1e-30), torch.zeros_like(sc))
        g = torch.einsum('nbd,nb->bd', Z, sc) / Z.shape[0]
        return g, None, None, None, None, None


class DPO_reg(_RegBase):
    def __init__(self, solver, instance=1, sigma=0.1, num_samples=10, lr=1e-1, seed=0,
                 scheduler=False, logger_backend="tb", **kwd):
        self.sigma = sigma
        self.num_samples = num_samples
        self.instance = instance
        self.logger_backend = logger_backend
        super().__init__(solver, lr, seed, scheduler, **kwd)
        self.method_name, self.pert_value = "DPO", float(self.sigma)
        self._set_kappa(self.sigma * math.sqrt(self.n_dim))

    def _dpo_loss(self, u, y, sol, m):
        if hasattr(self.solver, "solve_batch"):
            return self._dpo_loss_batched(u, y, sol, m)
        return self._dpo_loss_loop(u, y, sol, m)

    def _dpo_loss_batched(self, u, y, sol, m):
        """Same values and gradients as _dpo_loss_loop, the solves of the whole batch in one vectorized call.
        The noise is drawn per sample in the same order (same random stream as the loop)."""
        N, B = int(self.num_samples), len(u)
        sampler = torch.distributions.Normal(0.0, 1.0)
        Z = torch.cat([sampler.sample([N, 1] + list(u.shape[1:])).type(u.dtype) for _ in range(B)], 1)  # (N, B, D)
        if self.grad_mode in ("b", "ab", "u"):
            if "a" in self.grad_mode:
                Z = torch.cat([Z, -Z], 0)
            op = _PerturbedBatchG.apply(u, Z, float(self.sigma), self.solver, m, self.grad_mode)
        else:
            op = _PerturbedBatch.apply(u, Z, float(self.sigma), self.solver, m)
        loss = 0
        for i in range(B):
            loss += y[i].dot(sol[i] - op[i])
        return loss / B

    def _dpo_loss_loop(self, u, y, sol, m):
        loss = 0
        for i in range(len(u)):
            def solver(y_):
                out = []
                for j in range(len(y_)):
                    out.append(batch_solve(self.solver, y_[j], m[i], batched=False).unsqueeze(0))
                return torch.cat(out).float()
            op = perturbations.perturbed(solver, num_samples=self.num_samples, sigma=self.sigma,
                                         noise='normal', batched=False)(u[i])
            loss += y[i].dot(sol[i] - op)
        return loss / len(u)

    def training_step(self, batch, batch_idx):
        x, y, sol, m = batch
        y = self._tn(y)
        y_hat = self(x).squeeze()
        log_cost_norm(self, y_hat)
        train_regret = regret_fn(self.solver, y_hat, y, sol, m)
        u, pen = self.reg_apply(y_hat, y, batch_idx)
        self._diag_track(y_hat, u)
        loss = self._dpo_loss(u, y, sol, m) + pen
        self._diag_perturb(batch_idx, u, self._solve_idx(m),
                           lambda uu, idx, g: uu + self.sigma * torch.randn(uu.shape, generator=g),
                           lambda d, idx: d, self.diag_mc, true_dec=sol)
        self.log("train_loss", loss, prog_bar=True, on_step=False, on_epoch=True, )
        self.log("train_regret", train_regret, prog_bar=True, on_step=False, on_epoch=True, )
        return loss

    def validation_step(self, batch, batch_idx):
        x, y, sol, m = batch
        y_hat = self(x).squeeze()
        u, _ = self.reg_apply(y_hat, y)
        return self._log_val(y_hat, y, sol, m, self._dpo_loss(u, y, sol, m))


# ----------------------------------------------------------------------------- named variants
def _variant(base, name, mode, **attrs):
    cls = type(name, (base,), {"reg_mode": mode, **attrs})
    globals()[name] = cls
    return cls


for _M, _B in (("SPO", SPO_reg), ("DBB", DBB_reg), ("DPO", DPO_reg)):
    for _suffix, _mode in (("std", "none"), ("rs", "rs"), ("rsg", "rsg"), ("rng", "rng"),
                           ("rc", "rc"), ("l2p", "l2p"), ("rn2", "rn")):
        _variant(_B, f"{_M}_{_suffix}", _mode)
    _variant(_B, f"{_M}_tn", "none", target_norm=True)     # target normalization
    _variant(_B, f"{_M}_tnrs", "rs", target_norm=True)     # target normalization + shrinkage
    _variant(_B, f"{_M}_tnrn", "rn", target_norm=True)     # target normalization + normalization
    _variant(_B, f"{_M}_tnrc", "rc", target_norm=True)     # target normalization + clipping
    _variant(_B, f"{_M}_tnl2p", "l2p", target_norm=True)   # target normalization + L2 penalty
    _variant(_B, f"{_M}_rnd", "rnd")                       # normalization to c * ||delta_i||
    _variant(_B, f"{_M}_rsd", "rsd")                       # shrinkage with kappa_i = c * ||delta_i||
    _variant(_B, f"{_M}_tnrnd", "rnd", target_norm=True)
    _variant(_B, f"{_M}_tnrsd", "rsd", target_norm=True)
    _variant(_B, f"{_M}_rnu", "rnu")                       # rnd with the radius at unit perturbation intensity
    _variant(_B, f"{_M}_rsu", "rsu")                       # rsd with the radius at unit perturbation intensity
    _variant(_B, f"{_M}_tnrnu", "rnu", target_norm=True)
    _variant(_B, f"{_M}_tnrsu", "rsu", target_norm=True)
    _variant(_B, f"{_M}_rnud", "rnud")                     # DPO: rnu with the radius along one direction
    _variant(_B, f"{_M}_rsud", "rsud")
    _variant(_B, f"{_M}_tnrnud", "rnud", target_norm=True)
    _variant(_B, f"{_M}_tnrsud", "rsud", target_norm=True)
    _variant(_B, f"{_M}_rcu", "rcu")                       # clipping, radius at unit perturbation intensity
    _variant(_B, f"{_M}_tnrcu", "rcu", target_norm=True)
    _variant(_B, f"{_M}_rcud", "rcud")                     # DPO: idem, radius along one direction
    _variant(_B, f"{_M}_tnrcud", "rcud", target_norm=True)
    _gm = ("b", "ab", "u") if _M == "DPO" else ("u", "c")          # decision-difference transformations
    for _v, _mode in (("std", "none"), ("rcu", "rcu"), ("rsu", "rsu"), ("rcud", "rcud"), ("rsud", "rsud"),
                      ("rs", "rs"), ("rc", "rc")):
        for _g in _gm:
            _variant(_B, f"{_M}_{_v}_g{_g}", _mode, grad_mode=_g)
    for _v, _mode in (("std", "none"),):
        for _g in _gm:
            _variant(_B, f"{_M}_tn_g{_g}", _mode, grad_mode=_g, target_norm=True)
    for _v in ("rcu", "rsu", "rcud", "rsud", "rs", "rc"):
        for _g in _gm:
            _variant(_B, f"{_M}_tn{_v}_g{_g}", _v, grad_mode=_g, target_norm=True)
    for _v in ("rnu", "rnud"):                                              # r^n_{delta,1} with _g*
        for _g in _gm:
            _variant(_B, f"{_M}_{_v}_g{_g}", _v, grad_mode=_g)
            _variant(_B, f"{_M}_tn{_v}_g{_g}", _v, grad_mode=_g, target_norm=True)
    for _v in ("rsu", "rsud", "rcu", "rcud", "rs", "rc"):                  # sg combined with _g*
        for _g in _gm:
            _variant(_B, f"{_M}_{_v}_sg_g{_g}", _v, sg_scale=True, grad_mode=_g)
    for _v in ("rs", "rc", "rnu", "rsu", "rcu", "rnud", "rsud", "rcud"):   # stop-gradient on the scale
        _variant(_B, f"{_M}_{_v}_sg", _v, sg_scale=True)
        _variant(_B, f"{_M}_tn{_v}_sg", _v, sg_scale=True, target_norm=True)

REBUTTAL_MODELS = [f"{M}_{s}" for M in ("SPO", "DBB", "DPO")
                   for s in ("std", "rs", "rsg", "rng", "rc", "l2p", "rn2", "tn", "tnrs", "tnrn", "tnrc", "tnl2p")]
