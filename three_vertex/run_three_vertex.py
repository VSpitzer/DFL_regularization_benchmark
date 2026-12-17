"""Three-vertex problem (Section 6.1): train every configuration of a spec with ten seeds.

Each record holds the configuration, the seed, the validation and test regrets, and the per-epoch history
of the cost vector stability ratio rho_eta (rho_eta.py), so that the same runs give Table 1 and Figure 1.

    python run_three_vertex.py --make_spec                     # writes specs/three_vertex.json
    python run_three_vertex.py --spec specs/three_vertex.json --out results/three_vertex.jsonl \
        [--shard i --nshards n]

The run is resumable: configurations already present in --out are skipped. Training is deterministic
(seeded generator, deterministic algorithms), and the rho_eta probe draws its noise from its own
generator, so a rerun reproduces every record of results/three_vertex.jsonl.gz.

Models (Trainer/PO_models_rebuttal.py): {SPO,DPO,DBB}_{variant}, with variant
    std   standard method                 tn    standard method, normalized targets
    rs    shrinkage r^s (kappa)           tnrs  shrinkage, normalized targets
    rc    clipping r^c (kappa)            tnrc  clipping, normalized targets
    rn2   normalization r^n               tnrn  normalization, normalized targets
    l2p   L2 penalty (lam)                tnl2p L2 penalty, normalized targets
    rnd   normalization to c ||delta_i||  tnrnd the same, normalized targets      (extension, --family rd)
    rsd   shrinkage, kappa_i = c ||delta_i||  tnrsd the same, normalized targets  (extension, --family rd)
    rnu, rsu, tnrnu, tnrsu: as rnd / rsd with ||delta_i|| at unit perturbation intensity (--family rdu)
    rnud, rsud (and tn): DPO, as rnu / rsu with the radius along one direction; --family pert5 trains the
    standard method and the latest variants with alpha, lambda, sigma in {0.1, 0.5, 1, 2, 10}; --family pert5c the
    clipping rcu / rcud (and tn) on the same grid

    python run_three_vertex.py --make_spec --family rd            # specs/three_vertex_rd.json
    python run_three_vertex.py --spec specs/three_vertex_rd.json --out results/three_vertex_rd.jsonl

The probe also records the fraction of samples with rho_eta < 1, and the perturbation stability ratio
xi_eta (mean log10 and fraction < 1); rho_eta itself is unchanged.
"""
import argparse
import json
import os
import random
import sys
import time
import types

import numpy as np
import torch
import pytorch_lightning as pl

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from rho_eta import RhoEtaProbe                          # noqa: E402
from Trainer.data_utils import DataModule                # noqa: E402
from Trainer.instability_problem import InstabilityProblem   # noqa: E402
from Trainer.utils import regret_fn                      # noqa: E402
import Trainer.PO_models_rebuttal as R                    # noqa: E402

N_SEEDS = 10
PERT = {"SPO": "alpha", "DPO": "sigma", "DBB": "lambda_val"}
PERT_GRID = {"SPO": [0.5, 2.0, 10.0], "DPO": [0.1, 0.5, 1.0], "DBB": [0.1, 1.0, 10.0]}
LR_GRID = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]
KAPPA_GRID = [1.0, 100.0, 10000.0]
LAM_GRID = [0.1, 1.0]
INSTANCES = [1, 2, 3]                                    # b = 1, 10, 100
VARIANTS = ("std", "rs", "rc", "rn2", "l2p", "tn", "tnrs", "tnrc", "tnrn", "tnl2p")
RD_VARIANTS = ("rnd", "rsd", "tnrnd", "tnrsd")
RDU_VARIANTS = ("rnu", "rsu", "tnrnu", "tnrsu")
# rnu / rsu: perturbation values keeping ||r|| / ||delta_i|| >= 1 for c = 1 (c alpha, c / lambda, c / sigma)
PERT_GRID_UNIT = {"SPO": [2.0, 4.0, 10.0], "DPO": [0.1, 0.25, 0.5], "DBB": [0.1, 0.25, 0.5]}
# --family pert5: standard method and latest per-sample radius variants on a common grid
PERT5 = [0.1, 0.5, 1.0, 2.0, 10.0]
PROBE_REG = {"none": "none", "rs": "rp", "rc": "rc", "rn": "rn", "l2p": "none", "rnd": "rnd", "rsd": "rp", "rnu": "rnd", "rsu": "rp", "rnud": "rnd", "rsud": "rp", "rcu": "rc", "rcud": "rc"}


def make_spec():
    """The grid of Table 3 (Appendix C) for the three-vertex problem: 2700 configurations."""
    spec = []
    for inst in INSTANCES:
        for M in ("SPO", "DPO", "DBB"):
            for lr in LR_GRID:
                for pert in PERT_GRID[M]:
                    base = {"instance": inst, "lr": lr, PERT[M]: pert, "max_epochs": 30, "scheduler": True}
                    if M == "DPO":
                        base["num_samples"] = 5
                    for v in VARIANTS:
                        model = f"{M}_{v}"
                        if v in ("rs", "rc", "tnrs", "tnrc"):
                            spec += [dict(base, model=model, kappa=k) for k in KAPPA_GRID]
                        elif v in ("l2p", "tnl2p"):
                            spec += [dict(base, model=model, lam=lam) for lam in LAM_GRID]
                        else:
                            spec.append(dict(base, model=model))
    return spec


def make_spec_rd(crads=(1.0,)):
    """The per-sample radius variants: rnd (middle perturbation value only, the perturbation
    hyperparameter cancels) and rsd (full grid), without / with target normalization."""
    spec = []
    for inst in INSTANCES:
        for M in ("SPO", "DPO", "DBB"):
            for lr in LR_GRID:
                for v in RD_VARIANTS:
                    perts = [PERT_GRID[M][1]] if v.endswith("rnd") else PERT_GRID[M]
                    for pert in perts:
                        for c in crads:
                            base = {"instance": inst, "lr": lr, PERT[M]: pert, "max_epochs": 30, "scheduler": True}
                            if M == "DPO":
                                base["num_samples"] = 5
                            spec.append(dict(base, model=f"{M}_{v}", crad=c))
    return spec


def make_spec_rdu(crads=(1.0,)):
    """rnu / rsu (radius at unit perturbation intensity), perturbation grid PERT_GRID_UNIT."""
    spec = []
    for inst in INSTANCES:
        for M in ("SPO", "DPO", "DBB"):
            for lr in LR_GRID:
                for v in RDU_VARIANTS:
                    for pert in PERT_GRID_UNIT[M]:
                        for c in crads:
                            base = {"instance": inst, "lr": lr, PERT[M]: pert, "max_epochs": 30, "scheduler": True}
                            if M == "DPO":
                                base["num_samples"] = 5
                            spec.append(dict(base, model=f"{M}_{v}", crad=c))
    return spec


def make_spec_pert5():
    """Standard method (std, tn) and the latest per-sample radius variants (rnu / rsu for SPO and DBB,
    rnud / rsud for DPO, c = 1), alpha, lambda, sigma in PERT5."""
    spec = []
    for inst in INSTANCES:
        for M in ("SPO", "DPO", "DBB"):
            new = ("rnud", "rsud", "tnrnud", "tnrsud") if M == "DPO" else ("rnu", "rsu", "tnrnu", "tnrsu")
            for lr in LR_GRID:
                for pert in PERT5:
                    base = {"instance": inst, "lr": lr, PERT[M]: pert, "max_epochs": 30, "scheduler": True}
                    if M == "DPO":
                        base["num_samples"] = 5
                    spec += [dict(base, model=f"{M}_{v}") for v in ("std", "tn")]
                    spec += [dict(base, model=f"{M}_{v}", crad=1.0) for v in new]
    return spec


def make_spec_pert5c():
    """The clipping r^c_{delta,1} (rcu; DPO: rcud, radius along one direction), c = 1, without and with
    target normalization, alpha, lambda, sigma in PERT5."""
    spec = []
    for inst in INSTANCES:
        for M in ("SPO", "DPO", "DBB"):
            new = ("rcud", "tnrcud") if M == "DPO" else ("rcu", "tnrcu")
            for lr in LR_GRID:
                for pert in PERT5:
                    base = {"instance": inst, "lr": lr, PERT[M]: pert, "max_epochs": 30, "scheduler": True}
                    if M == "DPO":
                        base["num_samples"] = 5
                    spec += [dict(base, model=f"{M}_{v}", crad=1.0) for v in new]
    return spec


def make_spec_ft():
    """r^s_{delta,1} (rsu; DPO: rsud) with fine-tuning: 25 epochs regularized, last 5 with the per-sample scale
    frozen (ft_epochs = 5), without and with target normalization, alpha, lambda, sigma in PERT5."""
    spec = []
    for inst in INSTANCES:
        for M in ("SPO", "DPO", "DBB"):
            new = ("rsud", "tnrsud") if M == "DPO" else ("rsu", "tnrsu")
            for lr in LR_GRID:
                for pert in PERT5:
                    base = {"instance": inst, "lr": lr, PERT[M]: pert, "max_epochs": 30, "scheduler": True}
                    if M == "DPO":
                        base["num_samples"] = 5
                    spec += [dict(base, model=f"{M}_{v}", crad=1.0, ft_epochs=5) for v in new]
    return spec


SG_VARIANTS = tuple(t + v + "_sg" for v in ("rs", "rc", "rnu", "rsu", "rcu", "rnud", "rsud", "rcud") for t in ("", "tn"))


GRAD_VARIANTS = tuple(f"{t}{v}_g{g}" for t in ("", "tn") for v in ("std", "rcu", "rsu", "rcud", "rsud", "rs", "rc")
                      for g in ("u", "c", "b", "ab") if not (t == "tn" and v == "std")) \
    + tuple(f"tn_g{g}" for g in ("u", "c", "b", "ab"))


GRADSG_VARIANTS = tuple(f"{v}_sg_g{g}" for v in ("rsu", "rsud", "rcu", "rcud", "rs", "rc") for g in ("u", "c", "b", "ab"))


def make_spec_xvertex(xs=(12,), lrs=(0.01, 0.1)):
    """X-vertex problem (regular X-gon, the vertex closest to the direction of vertex B pushed out to b = 1, 10,
    100): original gradient against unit edges (SPO / DBB) and the control variate (+ unit edges without
    regularization) for DPO; without regularization (perturbations in PERT5) and with r^s (kappa in {1, 100},
    article's perturbation grids); with and without target normalization; lr in {0.01, 0.1, 1} (0.1 is selected in
    all 27 three-vertex cells; lr in {0.01, 0.1} by default)."""
    spec = []
    for X in xs:
        for inst in INSTANCES:
            for M in ("SPO", "DPO", "DBB"):
                g_none = ("", "_gb", "_gu") if M == "DPO" else ("", "_gu")
                g_rs = ("", "_gb") if M == "DPO" else ("", "_gu")
                for lr in lrs:
                    base0 = {"instance": inst, "lr": lr, "max_epochs": 30, "scheduler": True, "n_vertices": X,
                             "n_far": 1}
                    if M == "DPO":
                        base0["num_samples"] = 5
                    for pert in PERT5:
                        spec += [dict(base0, **{PERT[M]: pert}, model=f"{M}_{v}{g}")
                                 for v in ("std", "tn") for g in g_none]
                    for pert in PERT_GRID[M]:
                        spec += [dict(base0, **{PERT[M]: pert}, model=f"{M}_{v}{g}", kappa=k)
                                 for v in ("rs", "tnrs") for g in g_rs for k in (1.0, 100.0)]
    return spec


def make_spec_gradfull2():
    """Complement of --family gradfull: DPO with r^s / r^c combined with the control variate and unit edges
    (kappa in {1, 100}, lr in {0.01, 0.1, 1}, article's perturbation grid, +/- target normalization)."""
    spec = []
    for inst in INSTANCES:
        for lr in (0.01, 0.1, 1.0):
            for pert in PERT_GRID["DPO"]:
                base = {"instance": inst, "lr": lr, "sigma": pert, "max_epochs": 30, "scheduler": True, "num_samples": 5}
                spec += [dict(base, model=f"DPO_{t}{r}_gu", kappa=k) for r in ("rs", "rc") for t in ("", "tn")
                         for k in (1.0, 100.0)]
    return spec


def make_spec_xvertex2(xs=(12,), lrs=(0.01, 0.1)):
    """Complement of --family xvertex: r^c for the three methods (original and transformed gradients) and DPO
    with r^s / r^c combined with the control variate and unit edges."""
    spec = []
    for X in xs:
        for inst in INSTANCES:
            for M in ("SPO", "DPO", "DBB"):
                for lr in lrs:
                    base = {"instance": inst, "lr": lr, "max_epochs": 30, "scheduler": True, "n_vertices": X, "n_far": 1}
                    if M == "DPO":
                        base["num_samples"] = 5
                    regs = [("rc", g) for g in (("", "_gb", "_gu") if M == "DPO" else ("", "_gu"))]
                    if M == "DPO":
                        regs.append(("rs", "_gu"))
                    for pert in PERT_GRID[M]:
                        spec += [dict(base, **{PERT[M]: pert}, model=f"{M}_{t}{r}{g}", kappa=k)
                                 for r, g in regs for t in ("", "tn") for k in (1.0, 100.0)]
    return spec


def make_spec_delta_g(lrs=(0.01, 0.1)):
    """Per-sample r^n_{delta,1}, r^s_{delta,1}, r^c_{delta,1} (c = 1, unit intensity; DPO along one direction)
    combined with unit edges (SPO / DBB) or the control variate + unit edges (DPO), +/- target normalization,
    PERT5. Three-vertex: only the transformed variants (original-gradient references: --family pert5 / pert5c);
    12-vertex: original and transformed, plus the standard method (as in --family xvertex)."""
    spec = []
    for X in (3, 12):
        for inst in INSTANCES:
            for M in ("SPO", "DPO", "DBB"):
                regs = ("rnud", "rsud", "rcud") if M == "DPO" else ("rnu", "rsu", "rcu")
                gs = ("_gu",) if X == 3 else ("", "_gu")
                for lr in lrs:
                    base = {"instance": inst, "lr": lr, "max_epochs": 30, "scheduler": True, "crad": 1.0}
                    if X != 3:
                        base.update(n_vertices=X, n_far=1)
                    if M == "DPO":
                        base["num_samples"] = 5
                    for pert in PERT5:
                        spec += [dict(base, **{PERT[M]: pert}, model=f"{M}_{t}{r}{g}")
                                 for r in regs for g in gs for t in ("", "tn")]
    return spec


def make_spec_kappa2(kappa=2.0):
    """kappa = 2 for the two kappa-tuned rows, with and without target normalization, on the grids of the existing
    kappa-tuned runs: three-vertex, perturbation grid of Table 3, lr in LR_GRID for SPO and {0.01, 0.1, 1} for DPO /
    DBB (the learning rates run with the correction); 12-vertex, lr in {0.01, 0.1}. Correction: unit edges (SPO /
    DBB), control variate + unit edges (DPO)."""
    spec = []
    for X in (3, 12):
        for inst in INSTANCES:
            for M in ("SPO", "DPO", "DBB"):
                lrs = (0.01, 0.1) if X == 12 else (LR_GRID if M == "SPO" else (0.01, 0.1, 1.0))
                for lr in lrs:
                    for pert in PERT_GRID[M]:
                        base = {"instance": inst, "lr": lr, PERT[M]: pert, "max_epochs": 30, "scheduler": True,
                                "kappa": kappa}
                        if X == 12:
                            base.update(n_vertices=12, n_far=1)
                        if M == "DPO":
                            base["num_samples"] = 5
                        spec += [dict(base, model=f"{M}_{t}rc{g}") for t in ("", "tn") for g in ("", "_gu")]
    return spec


def make_spec_gradfull():
    """Full-protocol comparison of the original gradient with the transformed ones (unit edges for SPO / DBB; the
    control variate, and the control variate with unit edges, for DPO): without regularization on PERT5 and with
    r^s, r^c (kappa in KAPPA_GRID) on the article's perturbation grids, each with and without target
    normalization. Configurations already run by --family grad (no regularization, no target normalization)
    are not repeated; the original-gradient references are results/three_vertex_pert5* and three_vertex.jsonl.gz."""
    spec = []
    for inst in INSTANCES:
        for M in ("SPO", "DPO", "DBB"):
            gms = ("b", "u") if M == "DPO" else ("u",)
            for lr in (0.01, 0.1, 1.0):     # 0.1 is selected in all 27 three-vertex cells
                base0 = {"instance": inst, "lr": lr, "max_epochs": 30, "scheduler": True}
                if M == "DPO":
                    base0["num_samples"] = 5
                for pert in PERT5:
                    spec += [dict(base0, **{PERT[M]: pert}, model=f"{M}_tn_g{g}") for g in gms]
                for pert in PERT_GRID[M]:
                    spec += [dict(base0, **{PERT[M]: pert}, model=f"{M}_{t}{r}_g{gms[0]}", kappa=k)
                             for r in ("rs", "rc") for t in ("", "tn") for k in (1.0, 100.0)]
    return spec


def make_spec_gradsg():
    """r^s_{delta,1} + sg (forward r(theta), gradient without radial projection) combined with the transformations
    of the decision differences: SPO / DBB unit edges, DPO control variate and control variate with unit edges;
    PERT5, no target normalization."""
    spec = []
    for inst in INSTANCES:
        for M in ("SPO", "DPO", "DBB"):
            models = [f"{M}_rsud_sg_gb", f"{M}_rsud_sg_gu"] if M == "DPO" else [f"{M}_rsu_sg_gu"]
            for lr in LR_GRID:
                for pert in PERT5:
                    base = {"instance": inst, "lr": lr, PERT[M]: pert, "max_epochs": 30, "scheduler": True,
                            "crad": 1.0}
                    if M == "DPO":
                        base["num_samples"] = 5
                    spec += [dict(base, model=mo) for mo in models]
    return spec


def make_spec_grad(regs_spo=("std", "rcu"), regs_dpo=("std", "rcud")):
    """Transformations of the decision differences (gradient at u, before the Jacobian of r): SPO / DBB 'u'
    (unit edge) and 'c' (unit edge weighted by the true regret of the mistake); DPO 'b' (control variate
    y*(u)), 'ab' (antithetic + control variate), 'u' (control variate, unit edge). Without and with r^c_{delta,1}
    (c = 1), alpha, lambda, sigma in PERT5, no target normalization."""
    spec = []
    for inst in INSTANCES:
        for M in ("SPO", "DPO", "DBB"):
            regs, gms = (regs_dpo, ("b", "ab", "u")) if M == "DPO" else (regs_spo, ("u", "c"))
            for lr in LR_GRID:
                for pert in PERT5:
                    base = {"instance": inst, "lr": lr, PERT[M]: pert, "max_epochs": 30, "scheduler": True}
                    if M == "DPO":
                        base["num_samples"] = 5
                    for r in regs:
                        for g in gms:
                            d = dict(base, model=f"{M}_{r}_g{g}")
                            if r != "std":
                                d["crad"] = 1.0
                            spec.append(d)
    return spec


def make_spec_sg():
    """Stop-gradient on the scale (forward r(theta), gradient without the radial projection), whole training:
    (a) the per-sample r^n_{delta,1}, r^s_{delta,1}, r^c_{delta,1} (rnu / rsu / rcu; DPO rnud / rsud / rcud), c = 1,
    alpha, lambda, sigma in PERT5 (as --family pert5 / pert5c); (b) the sample-independent r^s and r^c, kappa in
    KAPPA_GRID, on the article's perturbation grid (as the r^s / r^c runs of results/three_vertex.jsonl);
    without and with target normalization."""
    spec = []
    for inst in INSTANCES:
        for M in ("SPO", "DPO", "DBB"):
            regs = ("rnud", "rsud", "rcud") if M == "DPO" else ("rnu", "rsu", "rcu")
            for lr in LR_GRID:
                for pert in PERT5:
                    base = {"instance": inst, "lr": lr, PERT[M]: pert, "max_epochs": 30, "scheduler": True}
                    if M == "DPO":
                        base["num_samples"] = 5
                    spec += [dict(base, model=f"{M}_{t}{r}_sg", crad=1.0) for r in regs for t in ("", "tn")]
    for inst in INSTANCES:
        for M in ("SPO", "DPO", "DBB"):
            for lr in LR_GRID:
                for pert in PERT_GRID[M]:
                    base = {"instance": inst, "lr": lr, PERT[M]: pert, "max_epochs": 30, "scheduler": True}
                    if M == "DPO":
                        base["num_samples"] = 5
                    spec += [dict(base, model=f"{M}_{t}{r}_sg", kappa=k)
                             for r in ("rs", "rc") for t in ("", "tn") for k in KAPPA_GRID]
    return spec


def _probed(method, base):
    class Probed(base):
        def __init__(self, *a, probe=True, probe_noise=32, seed=0, ybar=1.0, n_dim=2, **kw):
            kw.setdefault("diag", False)
            kw.setdefault("y_norm_mean", ybar)
            kw.setdefault("n_dim", n_dim)
            super().__init__(*a, seed=seed, **kw)
            self._probe = RhoEtaProbe(num_noise=int(probe_noise), seed=987654 + int(seed)) if probe else None
            self._probe_history = []

        def training_step(self, batch, batch_idx):
            # the probe sees y_hat = model(x), recomputed without gradient (deterministic, no random
            # draw), the cost r(y_hat) fed to the perturbation, and the targets seen by the loss
            if self._probe is not None:
                x, y, sol, m = batch
                with torch.no_grad():
                    y_hat = self(x).squeeze()
                self._probe.observe(method=method, y_hat=y_hat, y=self._tn(y), m=m, solver=self.solver,
                                    reg=PROBE_REG[self.reg], kappa=self._probe_kappa(y),
                                    alpha=float(getattr(self, "alpha", 2.0)),
                                    lam=float(getattr(self, "lambda_val", 1.0)),
                                    sigma=float(getattr(self, "sigma", 1.0)))
            return super().training_step(batch, batch_idx)

        def _probe_kappa(self, y):
            k = self.kappa_for(self._tn(y))
            return k.detach().cpu().numpy().reshape(-1) if torch.is_tensor(k) else float(k)

        def on_train_epoch_end(self):
            if self._probe is None:
                return
            s = self._probe.epoch_summary()
            if s:
                s["epoch"] = int(self.current_epoch)
                self._probe_history.append(s)
    Probed.__name__ = base.__name__
    return Probed


MODELS = types.SimpleNamespace(**{f"{M}_{v}": _probed(M, getattr(R, f"{M}_{v}"))
                                  for M in ("SPO", "DBB", "DPO") for v in VARIANTS + RD_VARIANTS + RDU_VARIANTS
                                  + ("rnud", "rsud", "tnrnud", "tnrsud", "rcu", "tnrcu", "rcud", "tnrcud")
                                  + SG_VARIANTS + GRAD_VARIANTS + GRADSG_VARIANTS
                                  + tuple(f"{t}{v}_g{g}" for t in ("", "tn") for v in ("rnu", "rnud") for g in ("u", "c", "b", "ab"))
                                  if hasattr(R, f"{M}_{v}")})


def seed_all(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)


@torch.no_grad()
def evaluate(model, loader, solver):
    model.eval()
    tot, n = 0.0, 0
    for x, y, sol, m in loader:
        y_hat = model(x).squeeze()
        tot += float(regret_fn(solver, y_hat, y, sol, m)) * len(y)
        n += len(y)
    model.train()
    return tot / max(n, 1)


def run_one(params, seed, probe_noise=32, verbose=False):
    t0 = time.time()
    solver = InstabilityProblem(int(params["instance"]), n_vertices=int(params.get("n_vertices", 3)),
                                n_far=int(params.get("n_far", 1)))
    torch.use_deterministic_algorithms(True)
    g = torch.Generator()
    g.manual_seed(seed)
    seed_all(seed)
    data = DataModule(generator=g, num_workers=0, solver=solver)
    kwargs = {k: v for k, v in params.items() if k != "model"}
    model = getattr(MODELS, params["model"])(
        solver=solver, seed=seed, probe_noise=probe_noise,
        **({"probe": False} if os.environ.get("TV_NO_PROBE") else {}),   # the probe has its own generator
        ybar=float(data.train_df.y.norm(dim=-1).mean()), n_dim=int(data.train_df.y.shape[1]), **kwargs)
    trainer = pl.Trainer(max_epochs=int(kwargs["max_epochs"]), min_epochs=3, logger=False,
                         enable_checkpointing=False, enable_progress_bar=False, enable_model_summary=False,
                         check_val_every_n_epoch=1, num_sanity_val_steps=0)
    trainer.fit(model, datamodule=data)
    rec = dict(params, seed=seed)
    rec["val_regret"] = evaluate(model, data.val_dataloader(), solver)
    rec["test_regret"] = evaluate(model, data.test_dataloader(), solver)
    rec["probe_history"] = getattr(model, "_probe_history", None)
    if verbose:
        print("  seed {:>2}  val {:.4f}  test {:.4f}  ({:.1f}s)".format(
            seed, rec["val_regret"], rec["test_regret"], time.time() - t0), flush=True)
    return rec


def config_key(rec):
    measured = ("val_regret", "test_regret", "probe_history")
    return json.dumps({k: v for k, v in rec.items() if k not in measured}, sort_keys=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--make_spec", action="store_true", help="write specs/three_vertex.json and exit")
    ap.add_argument("--family", choices=["paper", "rd", "rdu", "pert5", "pert5c", "ft", "sg", "grad", "gradsg", "gradfull", "xvertex", "gradfull2", "xvertex2", "delta_g", "kappa2"], default="paper",
                    help="with --make_spec")
    ap.add_argument("--crad", type=float, nargs="+", default=[1.0], help="with --make_spec --family rd")
    ap.add_argument("--spec", help="JSON list of configurations")
    ap.add_argument("--out", help="output .jsonl path")
    ap.add_argument("--seeds", type=int, default=N_SEEDS)
    ap.add_argument("--probe_noise", type=int, default=32, help="DPO only: draws used to estimate E||d||")
    ap.add_argument("--shard", type=int, default=0, help="this worker's index")
    ap.add_argument("--nshards", type=int, default=1, help="number of workers")
    args = ap.parse_args()

    if args.make_spec:
        os.makedirs(os.path.join(HERE, "specs"), exist_ok=True)
        if args.family == "kappa2":
            path = os.path.join(HERE, "specs", "kappa2.json")
            spec = make_spec_kappa2()
        elif args.family == "delta_g":
            path = os.path.join(HERE, "specs", "delta_g.json")
            spec = make_spec_delta_g()
        elif args.family == "gradfull2":
            path = os.path.join(HERE, "specs", "three_vertex_gradfull2.json")
            spec = make_spec_gradfull2()
        elif args.family == "xvertex2":
            path = os.path.join(HERE, "specs", "xvertex2.json")
            spec = make_spec_xvertex2()
        elif args.family == "xvertex":
            path = os.path.join(HERE, "specs", "xvertex.json")
            spec = make_spec_xvertex()
        elif args.family == "gradfull":
            path = os.path.join(HERE, "specs", "three_vertex_gradfull.json")
            spec = make_spec_gradfull()
        elif args.family == "gradsg":
            path = os.path.join(HERE, "specs", "three_vertex_gradsg.json")
            spec = make_spec_gradsg()
        elif args.family == "grad":
            path = os.path.join(HERE, "specs", "three_vertex_grad.json")
            spec = make_spec_grad()
        elif args.family == "sg":
            path = os.path.join(HERE, "specs", "three_vertex_sg.json")
            spec = make_spec_sg()
        elif args.family == "ft":
            path = os.path.join(HERE, "specs", "three_vertex_ft.json")
            spec = make_spec_ft()
        elif args.family == "pert5c":
            path = os.path.join(HERE, "specs", "three_vertex_pert5c.json")
            spec = make_spec_pert5c()
        elif args.family == "pert5":
            path = os.path.join(HERE, "specs", "three_vertex_pert5.json")
            spec = make_spec_pert5()
        elif args.family == "rdu":
            path = os.path.join(HERE, "specs", "three_vertex_rdu.json")
            spec = make_spec_rdu(tuple(args.crad))
        elif args.family == "rd":
            path = os.path.join(HERE, "specs", "three_vertex_rd.json")
            spec = make_spec_rd(tuple(args.crad))
        else:
            path = os.path.join(HERE, "specs", "three_vertex.json")
            spec = make_spec()
        json.dump(spec, open(path, "w"), indent=1)
        print(f"wrote {path}: {len(spec)} configurations")
        return
    if not args.spec or not args.out:
        ap.error("--spec and --out are required (or --make_spec)")

    # Trainer/data_utils.py reads data/ relative to the working directory
    args.spec, args.out = os.path.abspath(args.spec), os.path.abspath(args.out)
    os.chdir(HERE)
    specs = json.load(open(args.spec))
    specs = [s for i, s in enumerate(specs) if i % args.nshards == args.shard]
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    done = set()
    if os.path.exists(args.out):
        for line in open(args.out):
            try:
                done.add(config_key(json.loads(line)))
            except Exception:
                continue
    with open(args.out, "a") as fh:
        for i, params in enumerate(specs):
            todo = [s for s in range(args.seeds) if config_key(dict(params, seed=s)) not in done]
            if not todo:
                continue
            print("[{}/{}] {}".format(i + 1, len(specs), params), flush=True)
            for seed in todo:
                fh.write(json.dumps(run_one(params, seed, probe_noise=args.probe_noise, verbose=True)) + "\n")
                fh.flush()


if __name__ == "__main__":
    main()
