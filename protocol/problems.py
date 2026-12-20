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


# ----------------------------------------------------------------------------- epfyn suite (6 and 24 items)
def epfy_items_data(market, n_items):
    """epf_year_problem with n_items delivery blocks of 24 / n_items hours (6: four-hour blocks, 24: hours) in place
    of the 12 two-hour blocks. Everything else as epfy: the same days, split, features (the 12-block day-ahead
    forecasts, so that only the decision problem changes), peaking lot and strike (84th percentile of the training
    days' daily mean price). Costs (n, n_items + 1)."""
    from epf import load_market, features
    dates, P, E = load_market(market)
    X0 = features(market, dates, E)
    nd = len(P)
    a0, a = nd - 3 * 364, nd - 364
    blocks = P.reshape(nd, n_items, 24 // n_items).mean(2)
    U = P.mean(1)
    C = np.c_[blocks, U - np.quantile(U[a0:a], 0.84)]
    mu, sd = X0[a0:a].mean(0), X0[a0:a].std(0) + 1e-9
    X = (X0 - mu) / sd
    third = np.arange(a, nd)
    week = (third - a) // 7
    va, te = third[week % 2 == 0], third[week % 2 == 1]
    return X[a0:a], C[a0:a], X[va], C[va], X[te], C[te]


def _epfyn(cell):
    """cell 'epfy6:<MARKET>_L<L>' or 'epfy24:<MARKET>_L<L>'."""
    from pyepo_benchmark import LeveragedPortfolioSolver
    fam, spec = cell.split(":")
    n = int(fam[len("epfy"):])
    market, L = spec.split("_L")[0], float(spec.split("_L")[1])
    solver = LeveragedPortfolioSolver(n, ELEC_K, L)
    en = PortfolioEnum(n, ELEC_K, L)
    blk = Block("all", *epfy_items_data(market, n))
    return Problem(cell, fam, [blk], lambda V, A: solver(V), enum=lambda A: en(A), binary=False,
                   regret_mode="aggregate")


# ----------------------------------------------------------------------------- spx suite (S&P 500 stocks)
# The epfy portfolio on S&P 500 data (SP500_prices/, from skfolio): the items are 12 stocks, the costs their next-day
# returns (%), and the leveraged lot an S&P 500 index future paying L * (index return - strike), strike at the 84th
# percentile of the training days' index returns. Train on 2010-2019, then 2020-2022 split by alternating weeks into
# validation (even weeks) and test (odd weeks). Features at the close of day t, for each stock and the index: the
# returns over 1, 5 and 20 days and the 20-day volatility, plus day of week and of year (sin, cos): 56 features.
SPX_STOCKS = ("AAPL", "MSFT", "JPM", "BAC", "XOM", "CVX", "JNJ", "UNH", "PG", "KO", "HD", "WMT")


@functools.lru_cache(maxsize=None)
def spx_problem_data(L, strike_q=0.84):
    import pandas as pd
    d = os.path.join(ROOT, "SP500_prices")
    P = pd.read_csv(os.path.join(d, "sp500_dataset.csv.gz"), index_col=0, parse_dates=True)[list(SPX_STOCKS)]
    I = pd.read_csv(os.path.join(d, "sp500_index.csv.gz"), index_col=0, parse_dates=True)["SP500"]
    R = 100 * pd.concat([P, I.rename("INDEX")], axis=1).pct_change()
    feats = [R, R.rolling(5).sum(), R.rolling(20).sum(), R.rolling(20).std()]
    t = R.index
    dow, doy = t.dayofweek.values, t.dayofyear.values
    cal = np.c_[np.sin(2 * np.pi * dow / 5), np.cos(2 * np.pi * dow / 5),
                np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)]
    X0 = np.c_[np.concatenate([f.values for f in feats], 1), cal]
    nxt = R.shift(-1).values                          # day t+1 returns, decided at the close of day t
    tr = np.where((t >= "2010-01-01") & (t <= "2019-12-31"))[0]
    third = np.where((t >= "2020-01-01") & ~np.isnan(nxt).any(1))[0]
    q = np.quantile(nxt[tr, -1], strike_q)
    C = np.c_[nxt[:, :-1], nxt[:, -1] - q]
    mu, sd = X0[tr].mean(0), X0[tr].std(0) + 1e-9
    X = (X0 - mu) / sd
    week = ((t[third] - t[third[0]]).days // 7).values
    va, te = third[week % 2 == 0], third[week % 2 == 1]
    return X[tr], C[tr], X[va], C[va], X[te], C[te]


def _spx(cell):
    """cell 'spx:L<L>'."""
    from pyepo_benchmark import LeveragedPortfolioSolver
    L = float(cell.split(":L")[1])
    m = len(SPX_STOCKS)
    solver = LeveragedPortfolioSolver(m, ELEC_K, L)
    en = PortfolioEnum(m, ELEC_K, L)
    blk = Block("all", *spx_problem_data(L))
    return Problem(cell, "spx", [blk], lambda V, A: solver(V), enum=lambda A: en(A), binary=False,
                   regret_mode="aggregate")


# ----------------------------------------------------------------------------- ff12 suite (Fama-French industries)
# The leveraged portfolio on the Fama-French 12 industry portfolios (Kenneth French's data library, daily,
# value-weighted returns in %), files in FF_industry_returns/ (see its README for the download). Items: the 12
# industries; leveraged lot: a market future paying L * (market excess return Mkt-RF - strike), strike at the 84th
# percentile of the training days' Mkt-RF. Train 2010-2019; 2020-2025 split by alternating weeks into validation
# (even weeks) and test (odd weeks). Features at the close of day t, for each industry and the market: the returns
# over 1, 5 and 20 days and the 20-day volatility, plus day of week and of year (sin, cos): 56 features.
FF_DIR = os.path.join(ROOT, "FF_industry_returns")
FF_FILES = {"industries": "12_Industry_Portfolios_daily_CSV.zip", "factors": "F-F_Research_Data_Factors_daily_CSV.zip"}
FF_PERIODS = dict(train=("2010-01-01", "2019-12-31"), third=("2020-01-01", "2025-12-31"))


def read_french_csv(path):
    """First table of a Kenneth French data-library CSV (zipped or not): rows YYYYMMDD, values in %. The industry
    file's first table holds the value-weighted returns."""
    import io, zipfile
    import pandas as pd
    if path.endswith(".zip"):
        with zipfile.ZipFile(path) as z:
            text = z.read(z.namelist()[0]).decode("latin-1")
    else:
        text = open(path, encoding="latin-1").read()
    lines = text.splitlines()
    i = next(k for k, l in enumerate(lines) if l.split(",")[0].strip().lower() in ("", "date") and len(l.split(",")) > 2)
    cols = [c.strip() for c in lines[i].split(",")[1:]]
    rows = []
    for l in lines[i + 1:]:
        f = [x.strip() for x in l.split(",")]
        if not (len(f[0]) == 8 and f[0].isdigit()):
            break
        rows.append([f[0]] + [float(x) for x in f[1:len(cols) + 1]])
    df = pd.DataFrame(rows, columns=["date"] + cols)
    df["date"] = pd.to_datetime(df["date"], format="%Y%m%d")
    return df.set_index("date")


@functools.lru_cache(maxsize=None)
def ff12_frames():
    ind = read_french_csv(os.path.join(FF_DIR, FF_FILES["industries"]))
    fac = read_french_csv(os.path.join(FF_DIR, FF_FILES["factors"]))
    ix = ind.index.intersection(fac.index)
    ind, fac = ind.loc[ix], fac.loc[ix]
    assert ind.shape[1] == 12 and {"Mkt-RF", "RF"} <= set(fac.columns)
    assert (ind.abs() < 99).all().all(), "missing values (-99.99) in the industry returns"
    return ind, fac


@functools.lru_cache(maxsize=None)
def ff12_problem_data(strike_q=0.84):
    import pandas as pd
    ind, fac = ff12_frames()
    mkt = (fac["Mkt-RF"] + fac["RF"]).rename("MKT")
    R = pd.concat([ind, mkt], axis=1)
    feats = [R, R.rolling(5).sum(), R.rolling(20).sum(), R.rolling(20).std()]
    t = R.index
    dow, doy = t.dayofweek.values, t.dayofyear.values
    cal = np.c_[np.sin(2 * np.pi * dow / 5), np.cos(2 * np.pi * dow / 5),
                np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)]
    X0 = np.c_[np.concatenate([f.values for f in feats], 1), cal]
    nxt_ind = ind.shift(-1).values                         # day t+1 returns, decided at the close of day t
    nxt_ex = fac["Mkt-RF"].shift(-1).values
    (a, b), (c, d) = FF_PERIODS["train"], FF_PERIODS["third"]
    ok = ~np.isnan(nxt_ind).any(1) & ~np.isnan(nxt_ex)
    tr = np.where((t >= a) & (t <= b) & ok)[0]
    third = np.where((t >= c) & (t <= d) & ok)[0]
    if t[third[-1]] < pd.Timestamp(d) - pd.Timedelta(days=10):
        raise ValueError(f"FF files end at {t[-1].date()}: they must cover {c} to {d}")
    q = np.quantile(nxt_ex[tr], strike_q)
    C = np.c_[nxt_ind, nxt_ex - q]
    mu, sd = X0[tr].mean(0), X0[tr].std(0) + 1e-9
    X = (X0 - mu) / sd
    week = ((t[third] - t[third[0]]).days // 7).values
    va, te = third[week % 2 == 0], third[week % 2 == 1]
    return X[tr], C[tr], X[va], C[va], X[te], C[te]


def ff_files_sha256():
    import hashlib
    out = {}
    for k, f in FF_FILES.items():
        p = os.path.join(FF_DIR, f)
        out[f] = hashlib.sha256(open(p, "rb").read()).hexdigest() if os.path.exists(p) else None
    return out


# ff12v: the epfy-like version on the same files. Weekly decisions; item i's cost is next week's realized volatility
# of industry i (annualised %, sqrt(52 * sum of squared daily returns)); the leveraged lot is a market variance swap
# paying L * (market realized volatility - strike), strike at the 84th percentile of the training weeks. Features at
# the end of week t: the realized volatility of the last 1, 4 and 13 weeks of each industry and the market (HAR)
# and the week of the year (sin, cos): 41 features. Train 2000-2019; 2020-2025 split by alternating weeks into
# validation (even) and test (odd). Weeks with fewer than 3 trading days are dropped.
FF12V_PERIODS = dict(train=("2000-01-01", "2019-12-31"), third=("2020-01-01", "2025-12-31"))


@functools.lru_cache(maxsize=None)
def ff12v_problem_data(strike_q=0.84):
    import pandas as pd
    ind, fac = ff12_frames()
    R = pd.concat([ind, (fac["Mkt-RF"] + fac["RF"]).rename("MKT")], axis=1)
    g = R.groupby(pd.Grouper(freq="W-FRI"))
    n = g.size()
    RV = np.sqrt((R ** 2).groupby(pd.Grouper(freq="W-FRI")).sum() * 52)[n >= 3]
    F = pd.concat([RV, RV.rolling(4).mean(), RV.rolling(13).mean()], axis=1)
    t = RV.index
    woy = t.isocalendar().week.values.astype(float)
    X0 = np.c_[F.values, np.sin(2 * np.pi * woy / 52), np.cos(2 * np.pi * woy / 52)]
    nxt = RV.shift(-1).values
    ok = ~np.isnan(X0).any(1) & ~np.isnan(nxt).any(1)
    (a, b), (c, d) = FF12V_PERIODS["train"], FF12V_PERIODS["third"]
    tr = np.where((t >= a) & (t <= b) & ok)[0]
    third = np.where((t >= c) & (t <= d) & ok)[0]
    if t[third[-1]] < pd.Timestamp(d) - pd.Timedelta(days=14):
        raise ValueError(f"FF files end at {R.index[-1].date()}: they must cover {c} to {d}")
    q = np.quantile(nxt[tr, -1], strike_q)
    C = np.c_[nxt[:, :-1], nxt[:, -1] - q]
    mu, sd = X0[tr].mean(0), X0[tr].std(0) + 1e-9
    X = (X0 - mu) / sd
    k = np.arange(len(third))
    va, te = third[k % 2 == 0], third[k % 2 == 1]
    return X[tr], C[tr], X[va], C[va], X[te], C[te]


def _ff12(cell):
    """cell 'ff12:L<L>' (returns) or 'ff12v:L<L>' (realized volatility)."""
    from pyepo_benchmark import LeveragedPortfolioSolver
    L = float(cell.split(":L")[1])
    solver = LeveragedPortfolioSolver(12, ELEC_K, L)
    en = PortfolioEnum(12, ELEC_K, L)
    fam = cell.split(":")[0]
    blk = Block("all", *(ff12v_problem_data() if fam == "ff12v" else ff12_problem_data()))
    return Problem(cell, fam, [blk], lambda V, A: solver(V), enum=lambda A: en(A), binary=False,
                   regret_mode="aggregate")


# ----------------------------------------------------------------------------- epfm suite (several futures)
# The epfy portfolio with three futures lots instead of one, so that some long decision differences lead to rarely
# profitable, costly choices (the "far vertex" of X-vertex): f0 the baseload lot of epfy (strike at the 84th
# percentile of the training days, leverage L), f1 a peak-hours lot (08:00-20:00) and f2 an off-peak lot, each with
# the strike at the 97th percentile of its training-day price and leverage 3 L. A lot is one distinct block or one
# futures lot (a futures lot can be repeated). Costs: block prices, then (underlying_f - strike_f).
EPFM_FUTURES = ((tuple(range(24)), 0.84, 1.0), (tuple(range(8, 20)), 0.97, 3.0),
                (tuple(range(0, 8)) + tuple(range(20, 24)), 0.97, 3.0))


class MultiFuturesSolver:
    """Exact solver: K lots, each a distinct asset (weight 1/K, value r_i / K) or a lot of futures f (notional
    lev_f / K, value lev_f e_f / K, repeatable). Optimum: v = max_f lev_f e_f; take the top assets with r_i > v (at
    most K) and fill the remaining lots with the best futures."""

    def __init__(self, m, K, lev):
        self.m, self.K, self.lev = m, K, np.asarray(lev, dtype=np.float64)

    def __call__(self, V):
        Vn = V.detach().cpu().numpy().astype(np.float64)
        A, E = Vn[:, :self.m], Vn[:, self.m:] * self.lev
        f = E.argmax(1)
        v = E[np.arange(len(Vn)), f]
        order = np.argsort(-A, axis=1)[:, :self.K]
        take = np.take_along_axis(A, order, 1) > v[:, None]
        Y = np.zeros_like(Vn)
        rows = np.repeat(np.arange(len(Vn)), self.K)
        Y[rows, order.ravel()] = take.ravel() / self.K
        Y[np.arange(len(Vn)), self.m + f] = self.lev[f] * (self.K - take.sum(1)) / self.K
        return torch.from_numpy(Y).float()


class MultiFuturesEnum:
    """All feasible decisions of MultiFuturesSolver(m, K, lev): a set S of at most K distinct assets and a multiset
    of K - |S| futures lots."""

    def __init__(self, m, K, lev):
        F = len(lev)
        rows = []
        for k in range(K + 1):
            for S in itertools.combinations(range(m), k):
                for fl in itertools.combinations_with_replacement(range(F), K - k):
                    y = np.zeros(m + F)
                    y[list(S)] = 1.0 / K
                    for f in fl:
                        y[m + f] += lev[f] / K
                    rows.append(y)
        self.Y = torch.tensor(np.array(rows), dtype=torch.float32)

    def __call__(self, A_or_B):
        B = A_or_B if isinstance(A_or_B, int) else len(A_or_B)
        return self.Y.unsqueeze(0).expand(B, -1, -1)


def epfm_problem_data(market, L):
    """Same days, features and split as benchmarks/epf.py epf_year_problem; costs (n, 12 + 3)."""
    from epf import load_market, features
    dates, P, E = load_market(market)
    X0 = features(market, dates, E)
    nd = len(P)
    a0, a = nd - 3 * 364, nd - 364
    cols = [P.reshape(nd, 12, 2).mean(2)]
    for hours, q, _ in EPFM_FUTURES:
        U = P[:, list(hours)].mean(1)
        cols.append((U - np.quantile(U[a0:a], q))[:, None])
    C = np.concatenate(cols, 1)
    mu, sd = X0[a0:a].mean(0), X0[a0:a].std(0) + 1e-9
    X = (X0 - mu) / sd
    third = np.arange(a, nd)
    week = (third - a) // 7
    va, te = third[week % 2 == 0], third[week % 2 == 1]
    lev = [L * k for _, _, k in EPFM_FUTURES]
    return (X[a0:a], C[a0:a], X[va], C[va], X[te], C[te]), MultiFuturesSolver(12, ELEC_K, lev), \
        MultiFuturesEnum(12, ELEC_K, lev)


def _epfm(cell):
    spec = cell.split(":")[1]
    market, L = spec.split("_L")[0], float(spec.split("_L")[1])
    d, solver, en = epfm_problem_data(market, L)
    blk = Block("all", *d)
    return Problem(cell, "epfm", [blk], lambda V, A: solver(V), enum=lambda A: en(A), binary=False,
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
        elif fam in ("ff12", "ff12v"):
            _cache[cell] = _ff12(cell)
        elif fam == "spx":
            _cache[cell] = _spx(cell)
        elif fam in ("epfy6", "epfy24"):
            _cache[cell] = _epfyn(cell)
        elif fam == "epfm":
            _cache[cell] = _epfm(cell)
        elif fam == "epfy":
            _cache[cell] = _epfy(cell)
        else:
            raise ValueError(cell)
    return _cache[cell]
