"""Arms, search space, cells and studies of the protocol 'options as hyperparameters, with mechanism ablations'
(Experimental_protocol_arms_to_analysis_2). Every arm is data: protocol/trainer.py trains, run_protocol.py runs.

Interpretations recorded here (the protocol text leaves them open):
  * A2 / C1, "g": the per-sample gradient direction at the estimate u (SPO+ / DBB: the decision difference d_i).
    A2 = d_i / ||d_i||; C1 = d_i / (mean of the nonzero ||d_j|| of the batch). DPO: A2 = control variate y*(u) plus
    each difference W over its length; A4 = control variate only; C1 = control variate, divided by the mean of the
    nonzero ||W|| of the batch (C1 is not defined for DPO in the text; kept for all three methods).
  * C2 (reference arms, X-vertex and standard-benchmark cells): r^n = theta / ||theta||; L2 penalty
    lam ||theta||^2 / mean||c|| with lam searched log-uniform in LAM_RANGE (a fourth dimension: the penalty has no
    meaning without it).
  * C3 (SPO+ only): the geometric-margin loss of Proposition H.6 (no clipping, no fix). Its maximizer is found
    exactly by enumeration where the feasible set is finite and small (X-vertex: the vertex set; electricity
    portfolio: its 299 decisions), and by the shifted-cost ascent of Proposition H.7 on the binary sets (shortest
    path, knapsack; at most trainer.GEOM_STEPS extra solver calls).
  * A0s (DPO only): the standard method with one extra perturbation sample (6 instead of 5), the compute-matched
    comparison for the fix, which uses one extra solver call per sample.
  * A0 and R at 128 trials: the 64-trial studies are continued to 128 trials (TPE is sequential and seeded, so the
    first 64 trials of a 128-trial study are the 64-trial study); the configuration selected at 64 and at 128
    trials are both re-trained on the fresh seeds.
"""
from dataclasses import dataclass

METHODS = ("SPO", "DPO", "DBB")
PERT_NAME = {"SPO": "alpha", "DPO": "epsilon", "DBB": "beta"}

# --- search space shared by every arm (section 1) ---------------------------------------------------------------
LR_RANGE = (1e-4, 1e-1)          # log-uniform
PERT_RANGE = (1e-2, 1e2)         # log-uniform
TARGET_NORM = (False, True)      # categorical
KAPPA = 1.0                      # clipping radius when clipping is on
LAM_RANGE = (1e-3, 1e1)          # C2 L2 penalty only (log-uniform)

# --- tuning (section 2) ----------------------------------------------------------------------------------------
N_TRIALS = 64
N_TRIALS_LONG = 128              # A0 and R: equal-budget controls
N_RANDOM_TRIALS = 15
HALVING = (3, 10)                # successive halving: every trial on 3 seeds, the better half completed on 10
N_STUDIES = 3                    # independent TPE studies (search seeds) per (cell, method, arm)
EPOCHS = 30
SENS_GRID = 9                    # sensitivity curves: perturbation scale on a 9-point log grid over PERT_RANGE


@dataclass(frozen=True)
class Arm:
    name: str
    description: str
    clip: object            # True / False, or "searched" (arm R)
    fix: object             # "none", "normalize", "cv" (A4), "rescale" (C1), or "searched" (R)
    ref: str = ""           # C2: "rn" or "l2p"; C3: "geom"
    methods: tuple = METHODS
    families: tuple = ("vertex3", "vertex12", "sp", "knapsack", "elec")
    extra_sample: bool = False
    checkpoints: tuple = (N_TRIALS,)
    dims: int = 3           # searched dimensions: lr, pert, tn (+ clip, fix for R; + lam for C2 L2)


_REF_FAMILIES = ("vertex3", "vertex12", "sp", "knapsack")

ARMS = (
    Arm("A0", "standard method", False, "none", checkpoints=(N_TRIALS, N_TRIALS_LONG)),
    Arm("A1", "clipping only, kappa = 1", True, "none"),
    Arm("A2", "gradient fix only", False, "normalize"),
    Arm("A3", "clipping + fix", True, "normalize"),
    Arm("A4", "DPO only: control variate without length normalization", False, "cv", methods=("DPO",)),
    Arm("A0s", "DPO only: standard method with one extra perturbation sample (compute-matched)", False, "none",
        methods=("DPO",), extra_sample=True),
    Arm("C1", "control: fix replaced by a constant rescale (batch-mean ||g||)", False, "rescale"),
    Arm("C2n", "reference: normalization r^n (Sahoo et al.)", False, "none", ref="rn", families=_REF_FAMILIES),
    Arm("C2l", "reference: L2 penalty", False, "none", ref="l2p", families=_REF_FAMILIES, dims=4),
    Arm("C3", "SPO+ only: geometric-margin loss (Propositions H.6, H.7)", False, "none", ref="geom",
        methods=("SPO",)),
    Arm("R", "recipe-HPO: TPE also toggles clipping and fix", "searched", "searched", dims=5,
        checkpoints=(N_TRIALS, N_TRIALS_LONG)),
)
# Extra arms, outside the frozen protocols (suite "epfyw" only): DBB with the fix weighted by the true regret of
# each decision difference, d_i / ||d_i|| * |c_i . d_i| / ||c_i|| (pyepo_benchmark._gx mode "c"): unit length as
# in A2, but an expensive mistake keeps a large weight.
EXTRA_ARMS = (
    Arm("A2w", "DBB: fix weighted by the true regret of the decision difference", False, "weighted",
        methods=("DBB",)),
)
# Clipping with a searched radius (suite "epfyk" only): kappa = k * mean training cost norm, k log-uniform in
# KAPPA_REL_RANGE (the fixed kappa = 1 of A1 / A3 / R is far below the cost norms of the price-scale problems, where
# clipping is then always on). Same clipping / fix settings as A1, A3 and R otherwise.
KAPPA_REL_RANGE = (0.1, 10.0)
KAPPA_ARMS = (
    Arm("A1k", "clipping only, kappa = k * mean ||c||, k searched", True, "none", dims=4),
    Arm("A3k", "clipping + fix, kappa = k * mean ||c||, k searched", True, "normalize", dims=4),
    Arm("Rk", "recipe-HPO with the clipping radius searched (k * mean ||c||)", "searched", "searched", dims=6,
        checkpoints=(N_TRIALS, N_TRIALS_LONG)),
)
# The same arms with the radius searched over a wider range (suite "epfykw"): k log-uniform in [0.001, 10], which
# includes kappa = 1 on the price-scale problems (k = 1 / mean ||c|| ~ 0.007-0.010 on epfy) as well as no clipping.
KAPPA_REL_RANGE_WIDE = (0.001, 10.0)
KAPPA_ARMS_WIDE = (
    Arm("A1kw", "clipping only, kappa = k * mean ||c||, k searched in [0.001, 10]", True, "none", dims=4),
    Arm("A3kw", "clipping + fix, kappa = k * mean ||c||, k searched in [0.001, 10]", True, "normalize", dims=4),
    Arm("Rkw", "recipe-HPO with the clipping radius searched in [0.001, 10] x mean ||c||", "searched", "searched",
        dims=6, checkpoints=(N_TRIALS, N_TRIALS_LONG)),
)
KAPPA_RANGE = {**{a.name: KAPPA_REL_RANGE for a in KAPPA_ARMS}, **{a.name: KAPPA_REL_RANGE_WIDE for a in KAPPA_ARMS_WIDE}}
ARM = {a.name: a for a in ARMS + EXTRA_ARMS + KAPPA_ARMS + KAPPA_ARMS_WIDE}

# --- cells (section 3) ------------------------------------------------------------------------------------------
CELLS = (
    [f"vertex3:c{i}" for i in (1, 2, 3)] + [f"vertex12:c{i}" for i in (1, 2, 3)]
    + [f"sp:q{q}" for q in (1, 4, 8)] + [f"knapsack:q{q}" for q in (1, 4, 8)]
    + [f"elec:L{L}" for L in (1, 10, 100)]
)
FAMILIES = {"vertex3": "X-vertex", "vertex12": "X-vertex", "sp": "shortest path", "knapsack": "knapsack",
            "elec": "electricity portfolio", "epfy": "epfy portfolio"}

# --- extra suite: the earlier EPF portfolio ("epfy"), outside the frozen main protocol ---------------------------
# The leveraged portfolio of benchmarks/epf.py as first designed: 12 two-hour blocks + a peaking-unit lot on price
# levels, day-ahead forecast features, last three years (two to train, alternating weeks of the third for
# validation / test), all 5 markets of Lago et al. (2021). Same arms, tuning and seeds as the electricity cells of
# the main protocol (C2 not run), one data block per cell. Its own frozen file: protocol/frozen_epfy.json.
EPFY_MARKETS = ("BE", "DE", "FR", "NP", "PJM")
EPFY_CELLS = tuple(f"epfy:{mk}_L{L}" for mk in EPFY_MARKETS for L in (1, 10, 100))
# "epfyw": the regret-weighted fix (EXTRA_ARMS) on the epfy cells at L = 10 and 100, paired with the epfy suite's
# A0 / A2 / R runs (same cells, seeds and tuning). Its own frozen file: protocol/frozen_epfyw.json.
EPFYW_CELLS = tuple(c for c in EPFY_CELLS if not c.endswith("_L1"))
# "epfm": the epfy portfolio with three futures lots, two of them rarely profitable at 3 L (problems.py,
# EPFM_FUTURES), L = 10 and 100; DBB only, arms A0, A2 and A2w at 64 trials. Own frozen file: frozen_epfm.json.
EPFM_CELLS = tuple(f"epfm:{mk}_L{L}" for mk in EPFY_MARKETS for L in (10, 100))
# "epfyn": the epfy portfolio with 6 (four-hour blocks) and 24 (hourly) items instead of 12, same markets, leverage,
# arms, tuning and seeds as epfy (problems.py, epfy_items_data). Own frozen file: frozen_epfyn.json.
EPFYN_CELLS = tuple(f"epfy{n}:{mk}_L{L}" for n in (6, 24) for mk in EPFY_MARKETS for L in (1, 10, 100))
# "spx": the same portfolio on S&P 500 data (12 stocks + an index future, next-day returns; problems.py, spx_problem_data),
# L = 1, 10, 100, all arms, tuning and seeds as epfy. Own frozen file: frozen_spx.json.
SPX_CELLS = tuple(f"spx:L{L}" for L in (1, 10, 100))
# "ff12": the same portfolio on the Fama-French 12 industry portfolios (daily) with a market future (problems.py,
# ff12_problem_data), L = 1, 10, 100, all arms, tuning and seeds as epfy. Own frozen file: frozen_ff12.json.
FF12_CELLS = tuple(f"ff12:L{L}" for L in (1, 10, 100))
# "ff12v": the epfy-like version on the same data (weekly realized volatilities, market variance swap; problems.py,
# ff12v_problem_data), L = 1, 10, 100, all arms. Own frozen file: frozen_ff12v.json.
FF12V_CELLS = tuple(f"ff12v:L{L}" for L in (1, 10, 100))
SUITES = {"main": tuple(CELLS), "epfy": EPFY_CELLS, "epfyw": EPFYW_CELLS, "epfm": EPFM_CELLS, "epfyn": EPFYN_CELLS,
          "spx": SPX_CELLS, "ff12": FF12_CELLS, "ff12v": FF12V_CELLS}
# "epfyk": the clipping arms with a searched radius (KAPPA_ARMS) on the 15 epfy cells, paired with the epfy suite's
# runs (same cells, seeds and tuning). Own frozen file: frozen_epfyk.json.
EPFYK_CELLS = EPFY_CELLS
SUITES["epfyk"] = EPFYK_CELLS
SUITES["epfykw"] = EPFYK_CELLS          # the wide-range radius (KAPPA_ARMS_WIDE); own frozen file frozen_epfykw.json
SUITE_ARMS = {"epfyw": "extra", "epfm": ("A0", "A2", "A2w"), "epfyk": "kappa", "epfykw": "kappaw"}
SUITE_METHODS = {"epfm": ("DBB",)}


def family(cell):
    return cell.split(":")[0]


def applicable(arm, method, cell):
    fam = family(cell)
    fam = "elec" if fam in ("epfy", "epfm", "epfy6", "epfy24", "spx", "ff12", "ff12v") else fam   # portfolio suites: the elec cells' arms
    return method in arm.methods and fam in arm.families


def opts(arm, tn, clip=None, fix=None, kappa_rel=None):
    """Options for protocol/trainer.train_run. clip / fix: the trial's choice for arms R and Rk (booleans);
    kappa_rel: the searched clipping radius of the KAPPA_ARMS, as a multiple of the mean training cost norm."""
    if arm.name in ("R", "Rk", "Rkw"):
        c, f = bool(clip), ("normalize" if fix else "none")
    else:
        c, f = bool(arm.clip), arm.fix
    o = dict(tn=bool(tn), clip=c, fix=f, ref=arm.ref, extra_sample=arm.extra_sample)
    if kappa_rel is not None:
        o["kappa_rel"] = float(kappa_rel)
    return o


# --- studies ---------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Study:
    id: str
    cell: str
    method: str
    arm: str
    rep: int
    checkpoints: tuple
    dims: int


# relative cost of one run, for ordering the queue (heaviest first; measured by the pilot)
COST = {"vertex3": 0.4, "vertex12": 0.4, "sp": 0.6, "knapsack": 0.9, "elec": 3 * 0.7, "epfy": 0.7, "epfm": 0.7, "epfy6": 0.6, "epfy24": 1.0, "spx": 2.4, "ff12": 2.5, "ff12v": 1.1}
METHOD_COST = {"SPO": 1.0, "DBB": 1.3, "DPO": 1.8}


def studies(suite="main"):
    out = []
    sel = SUITE_ARMS.get(suite)
    arms = EXTRA_ARMS if sel == "extra" else KAPPA_ARMS if sel == "kappa" else KAPPA_ARMS_WIDE if sel == "kappaw" \
        else tuple(ARM[n] for n in sel) if sel else ARMS
    for cell in SUITES[suite]:
        for m in SUITE_METHODS.get(suite, METHODS):
            for a in arms:
                if not applicable(a, m, cell):
                    continue
                ck = (N_TRIALS,) if isinstance(sel, tuple) else a.checkpoints     # listed arms: 64 trials only
                for r in range(N_STUDIES):
                    out.append(Study(f"{cell}|{m}|{a.name}|rep{r}", cell, m, a.name, r, ck, a.dims))
    key = lambda s: -(COST[family(s.cell)] * METHOD_COST[s.method] * s.checkpoints[-1])
    return sorted(out, key=key)
