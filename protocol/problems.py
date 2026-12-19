"""Problems of the protocol, in one interface for protocol/trainer.py.

    build(cell_id) -> Problem

A Problem holds one or more data blocks (the electricity portfolio has three chronological rolling-origin blocks,
every other cell one), a batched exact solver, and the training setting of its family:

  family     cells                       model           batch  scheduler                 regret
  vertex3    3-vertex c1-c3              MLP 1-10-2      10     ReduceLROnPlateau (val)  per sample
  vertex12   12-vertex c1-c3             MLP 1-10-2      10     ReduceLROnPlateau (val)  per sample
  sp         shortest path q1, q4, q8    linear          32     none                      per sample
  knapsack   knapsack q1, q4, q8         linear          32     none                      per sample
  elec       electricity portfolio L     linear          32     none                      aggregate

All problems are maximisations, y*(v) = argmax_y v.y. The solver takes (V, A): V the (B, m) cost estimates, A the
(B,) per-sample parameters (the rotation angle of an X-vertex sample; None elsewhere).

X-vertex: the data and the vertex sets are those of three_vertex/ (Trainer/instability_problem.py,
data/data_instability_problem.json: 100 / 100 / 100 samples, the feature is the rotation angle). The training
loop of the article's Lightning code is reproduced in plain PyTorch (protocol/trainer.py): same network, Adam,
ReduceLROnPlateau(factor 0.2, patience 2, min_lr 1e-6) on the validation regret, batches of 10 in data order, DBB
perturbation beta * c (not divided by the batch size), DPO with 5 Gaussian draws.

Electricity portfolio (protocol section 3), market ELEC_MARKET of the Lago et al. (2021) benchmark: one sample is
one day. Assets: the 12 two-hour delivery blocks; underlying: the daily (baseload) mean price. Returns are price
changes from the previous day, divided by the mean absolute block price of the block's training days (prices can
be zero or negative, so price changes are not divided by the previous price). The futures lot pays
L x (underlying return - financing cost), the cost at the 84th percentile of the training days' underlying returns.
Solver: LeveragedPortfolioSolver(12, 3, L) (three lots, each one distinct block or a futures lot), checked
against brute force over its 299 feasible decisions. Features: block prices of the previous day and of a week
before, day of week and week of year (sin / cos), holiday flag; standardized on the training days. Blocks: three
chronological rolling-origin blocks, each 730 training days, then 182 validation and 182 test days, shifted by
365 days, the last block ending at the last day. Regret: total regret over total |optimal value| (per-sample ratios
blow up when a day's optimal value is near zero).
"""
import functools
import itertools
import json
import os
import sys
from dataclasses import dataclass, field

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for p in (os.path.join(ROOT, "benchmarks"), os.path.join(ROOT, "three_vertex")):
    if p not in sys.path:
        sys.path.insert(0, p)

ELEC_TRAIN, ELEC_VAL, ELEC_TEST, ELEC_STEP, ELEC_BLOCKS = 730, 182, 182, 365, 3
ELEC_K = 3
ELEC_COST_QUANTILE = 0.84


@dataclass
class Block:
    name: str
    Xtr: np.ndarray
    Ctr: np.ndarray
    Xva: np.ndarray
    Cva: np.ndarray
    Xte: np.ndarray
    Cte: np.ndarray
    Atr: np.ndarray = None
    Ava: np.ndarray = None
    Ate: np.ndarray = None
    info: dict = field(default_factory=dict)


@dataclass
class Problem:
    cell: str
    family: str
    blocks: list
    solve: object                  # (V torch (B, m), A torch (B,) or None) -> torch (B, m) float32
    enum: object = None            # A -> (B, K, m) all feasible decisions (finite sets), or None
    binary: bool = False           # decisions in {0, 1}^m (Proposition H.7 applies)
    model: str = "linear"          # "linear" or "mlp10" (1-10-2, ReLU)
    bs: int = 32
    shuffle: bool = True
    scheduler: bool = False
    dbb_div_batch: bool = True     # DBB perturbation beta * c / B (benchmarks) or beta * c (X-vertex)
    regret_mode: str = "sample"    # "sample" or "aggregate"
    linear_baseline: bool = True   # least-squares two-stage: closed form (linear) or MSE-trained MLP


# ----------------------------------------------------------------------------- X-vertex
@functools.lru_cache(maxsize=None)
def _vertex_data():
    with open(os.path.join(ROOT, "three_vertex", "data", "data_instability_problem.json")) as f:
        d = json.load(f)
    x = np.array(d["inputs"], dtype=np.float32)
    y = np.array(d["outputs"], dtype=np.float32)
    m = np.array(d["params"], dtype=np.float32).reshape(-1)
    return x, y, m


class VertexSolver:
    """y*(v) over the rotated vertex set of each sample (InstabilityProblem.solve_batch: argmax, ties to the first
    vertex), and the enumeration of those sets."""

    def __init__(self, instance, n_vertices):
        from Trainer.instability_problem import InstabilityProblem, rotate
        self.p = InstabilityProblem(instance, n_vertices=n_vertices, n_far=1)
        self._rotate = rotate
        self._sets = {}

    def sets(self, A):
        A = np.asarray(A, dtype=np.float32).reshape(-1)
        out = np.empty((len(A), self.p.n_vertices, 2))
        base = self.p.base_vertices()
        for k, t in enumerate(A):
            key = t.item()
            s = self._sets.get(key)
            if s is None:
                s = self._sets[key] = np.array([self._rotate(t, v) for v in base])
            out[k] = s
        return out

    def __call__(self, V, A):
        sol = self.p.solve_batch(V.detach().numpy().astype(np.float32), A.numpy().astype(np.float32))
        return torch.from_numpy(sol).float()

    def enum(self, A):
        return torch.from_numpy(self.sets(A.numpy())).float()


def _vertex(cell, n_vertices):
    inst = int(cell.split(":c")[1])
    x, y, m = _vertex_data()
    sv = VertexSolver(inst, n_vertices)
    blk = Block("all", x[:100], y[:100], x[100:200], y[100:200], x[200:300], y[200:300],
                m[:100], m[100:200], m[200:300], info={"b": sv.p.b, "n_vertices": n_vertices})
    return Problem(cell, f"vertex{n_vertices}", [blk], sv, enum=sv.enum, binary=False, model="mlp10", bs=10,
                   shuffle=False, scheduler=True, dbb_div_batch=False, regret_mode="sample", linear_baseline=False)


# ----------------------------------------------------------------------------- shortest path, knapsack
def _bench(cell):
    from pyepo_benchmark import make_problem
    name, q = cell.split(":q")
    d, s = make_problem(name, int(q))
    blk = Block("all", *d)
    return Problem(cell, name, [blk], lambda V, A: s(V), enum=None, binary=True)


# ----------------------------------------------------------------------------- electricity portfolio
class PortfolioEnum:
    """All feasible decisions of LeveragedPortfolioSolver(m, K, L): a set S of at most K distinct assets (weight
    1/K each) and K - |S| futures lots (weight L (K - |S|) / K on the last coordinate)."""

    def __init__(self, m, K, L):
        rows = []
        for k in range(K + 1):
            for S in itertools.combinations(range(m), k):
                y = np.zeros(m + 1)
                y[list(S)] = 1.0 / K
                y[m] = L * (K - k) / K
                rows.append(y)
        self.Y = torch.tensor(np.array(rows), dtype=torch.float32)

    def __call__(self, A_or_B):
        B = A_or_B if isinstance(A_or_B, int) else len(A_or_B)
        return self.Y.unsqueeze(0).expand(B, -1, -1)


def elec_bounds(nd):
    out = []
    for i in range(ELEC_BLOCKS):
        c = nd - (ELEC_BLOCKS - 1 - i) * ELEC_STEP
        b = c - ELEC_TEST
        a = b - ELEC_VAL
        a0 = a - ELEC_TRAIN
        assert a0 >= 7, f"not enough days for {ELEC_BLOCKS} blocks"
        out.append((a0, a, b, c))
    return out


@functools.lru_cache(maxsize=None)
def _elec_raw(market):
    from epf import load_market, _holiday_flags
    dates, P, _ = load_market(market)
    import pandas as pd
    ts = pd.to_datetime(dates)
    dow = ts.dayofweek.values
    woy = ts.isocalendar().week.values.astype(float)
    cal = np.c_[_holiday_flags(market, dates), np.sin(2 * np.pi * dow / 7), np.cos(2 * np.pi * dow / 7),
                np.sin(2 * np.pi * woy / 52), np.cos(2 * np.pi * woy / 52)]
    Bp = P.reshape(len(P), 12, 2).mean(2)          # block prices (n, 12)
    U = P.mean(1)                                  # daily baseload price (n,)
    return dates, Bp, U, cal


def elec_problem_data(market, L):
    from pyepo_benchmark import LeveragedPortfolioSolver
    dates, Bp, U, cal = _elec_raw(market)
    nd = len(U)
    blocks = []
    for i, (a0, a, b, c) in enumerate(elec_bounds(nd)):
        t = np.arange(7, nd)                                         # days with a full feature vector
        scale = np.abs(Bp[a0:a]).mean()
        R = (Bp[t] - Bp[t - 1]) / scale                              # block returns
        Ru = (U[t] - U[t - 1]) / scale                               # underlying return
        X = np.c_[Bp[t - 1], Bp[t - 7], cal[t]]
        sel = lambda lo, hi: (t >= lo) & (t < hi)
        tr, va, te = sel(a0, a), sel(a, b), sel(b, c)
        cost = np.quantile(Ru[tr], ELEC_COST_QUANTILE)
        C = np.c_[R, Ru - cost]
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
        X = (X - mu) / sd
        info = dict(train=(str(dates[a0])[:10], str(dates[a - 1])[:10]), val=(str(dates[a])[:10], str(dates[b - 1])[:10]),
                    test=(str(dates[b])[:10], str(dates[c - 1])[:10]), scale=float(scale), cost=float(cost))
        blocks.append(Block(f"b{i}", X[tr], C[tr], X[va], C[va], X[te], C[te], info=info))
    solver = LeveragedPortfolioSolver(12, ELEC_K, L)
    return blocks, solver, PortfolioEnum(12, ELEC_K, L)


def _elec(cell, market):
    L = float(cell.split(":L")[1])
    blocks, solver, en = elec_problem_data(market, L)
    return Problem(cell, "elec", blocks, lambda V, A: solver(V), enum=lambda A: en(A), binary=False,
                   regret_mode="aggregate")


def leveraged_share(prob):
    """Instability check: share of samples whose optimal decision holds the leveraged (futures) lot, per block and
    split."""
    out = {}
    for blk in prob.blocks:
        for sp, C in (("train", blk.Ctr), ("val", blk.Cva), ("test", blk.Cte)):
            Y = prob.solve(torch.tensor(C, dtype=torch.float32), None)
            out[f"{blk.name}/{sp}"] = float((Y[:, -1] > 0).float().mean())
    return out


def brute_force_check(prob, n=500):
    """Max |solver value - brute-force value| over n samples of each block (finite feasible sets only)."""
    worst = 0.0
    for blk in prob.blocks:
        V = torch.tensor(blk.Ctr[:n], dtype=torch.float32)
        A = None if blk.Atr is None else torch.tensor(blk.Atr[:n])
        Y = prob.solve(V, A)
        best = (prob.enum(A if A is not None else len(V)) * V.unsqueeze(1)).sum(-1).max(1).values
        worst = max(worst, float(((Y * V).sum(1) - best).abs().max()))
    return worst


# ----------------------------------------------------------------------------- epfy suite
def _epfy(cell):
    """The earlier EPF portfolio (benchmarks/epf.py, epf_year_problem): cell 'epfy:<MARKET>_L<L>'. One data block;
    LeveragedPortfolioSolver(12, 3, L), so the same enumeration as the electricity cells; aggregate regret."""
    from epf import epf_year_problem
    spec = cell.split(":")[1]
    L = float(spec.split("_L")[1])
    d, solver = epf_year_problem(f"epfy_{spec}")
    en = PortfolioEnum(12, ELEC_K, L)
    blk = Block("all", *d, info=dict(getattr(solver, "split", {})))
    return Problem(cell, "epfy", [blk], lambda V, A: solver(V), enum=lambda A: en(A), binary=False,
                   regret_mode="aggregate")


# ----------------------------------------------------------------------------- entry point
_cache = {}


def build(cell):
    """cell id as in protocol/arms.py: vertex3:c1, vertex12:c2, sp:q4, knapsack:q8, elec:L10, epfy:BE_L100."""
    if cell not in _cache:
        from protocol.cells import ELEC_MARKET
        fam = cell.split(":")[0]
        if fam == "vertex3":
            _cache[cell] = _vertex(cell, 3)
        elif fam == "vertex12":
            _cache[cell] = _vertex(cell, 12)
        elif fam in ("sp", "knapsack"):
            _cache[cell] = _bench(cell)
        elif fam == "elec":
            _cache[cell] = _elec(cell, ELEC_MARKET)
        elif fam == "epfy":
            _cache[cell] = _epfy(cell)
        else:
            raise ValueError(cell)
    return _cache[cell]
