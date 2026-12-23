"""Worker of the protocol 'options as hyperparameters, with mechanism ablations' (protocol/, README).

Work items, claimed from a shared queue (one claim file per item, resumable: an interrupted worker restarted with
the same --worker id resumes its own items; Optuna studies live in sqlite files):
  baseline|<cell>         least-squares two-stage baseline of the cell (X-vertex: MSE-trained MLP, learning rate
                          selected on seeds 0-4, reported on the fresh seeds)
  <cell>|<method>|<arm>|rep<r>
      search   TPE (Optuna), the first 15 trials random; each trial scored by the mean validation regret over the
               selection seeds with successive halving: seeds 0-2 first, the trial is completed on seeds 3-9 only
               if its 3-seed mean is not above the median of the 3-seed means of the earlier trials (otherwise it is
               recorded as pruned with that mean). The electricity portfolio averages each seed over its 3 blocks.
      final    the best completed trial among the first 64 (and, for A0 and R, the first 128) trials is re-trained
               on the fresh seeds 100-109 (every block), with the diagnostics of protocol section 4
      sens     first study of each (cell, method, arm) only: regret against the perturbation scale on a 9-point log
               grid, at the selected learning rate and options, seeds 200-204
Records go to <root>/logs/w<worker>.jsonl, numbers rounded to 5 significant digits: one record per TPE trial
(parameters, per-seed validation regrets, 3-seed mean, value, pruned or not, seconds, solver calls), one per
final, sensitivity and baseline run and block (validation and test regret; final runs also carry the diagnostics).
Per-seed search runs are not logged separately, and test regrets of search runs are never recorded.
`python -m protocol.export` packs everything the analysis needs into one compressed file (see protocol/export.py).

    python run_protocol.py --worker 0                     # the full protocol (normally started by run_all.py)
    python run_protocol.py --worker 0 --pilot             # short pilot (see pilot.py)
"""
import argparse
import hashlib
import json
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import optuna  # noqa: E402
import torch  # noqa: E402

from protocol import arms as A  # noqa: E402
from protocol import seeds as S  # noqa: E402
from protocol import problems as PR  # noqa: E402
from protocol import trainer as T  # noqa: E402
from protocol.freeze import build, digest, OUT_SUITE  # noqa: E402

TS = optuna.trial.TrialState
PILOT_CELLS = {"main": ("vertex3:c3", "vertex12:c3", "sp:q4", "knapsack:q4", "elec:L10"),
               "epfy": ("epfy:BE_L100", "epfy:DE_L10"), "epfyw": ("epfy:FR_L100",), "epfm": ("epfm:FR_L100",),
               "epfyn": ("epfy6:BE_L100", "epfy24:BE_L100"), "spx": ("spx:L10",), "ff12": ("ff12:L10",), "ff12v": ("ff12v:L10",),
               "epfyk": ("epfy:BE_L100",), "epfykw": ("epfy:BE_L100",)}
PILOT = dict(trials=6, trials_long=8, random=3, final_seeds=2, sens_points=3, sens_seeds=1)


SIG = 5     # significant digits kept in the logs


def compact(x):
    """Round every float to SIG significant digits (recursively): the logs carry no more precision than the
    analysis can use, and are several times smaller."""
    if isinstance(x, float):
        return float(f"{x:.{SIG}g}") if x == x and abs(x) != float("inf") else None
    if isinstance(x, dict):
        return {k: compact(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [compact(v) for v in x]
    return x


def default_root(suite, pilot):
    name = "protocol" + ("" if suite == "main" else f"_{suite}") + ("_pilot" if pilot else "")
    return os.path.join(HERE, "results", name)


def h(item_id):
    return hashlib.md5(item_id.encode()).hexdigest()


def work_items(a):
    sts = A.studies(a.suite)
    cells = A.SUITES[a.suite]
    if a.pilot:
        cells = PILOT_CELLS[a.suite]
        sts = [s for s in sts if s.cell in cells and s.rep == 0]
    filt = lambda v, allowed: not allowed or v in allowed
    methods, arms, csel = (set(filter(None, x.split(","))) for x in (a.methods, a.arms, a.cells))
    items = [("baseline", c) for c in cells if filt(c, csel)]
    items += [("study", s) for s in sts if filt(s.cell, csel) and filt(s.method, methods) and filt(s.arm, arms)]
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--root", default="", help="results folder (default results/protocol, or results/protocol_pilot)")
    ap.add_argument("--db-dir", default="", help="sqlite files of the studies (default <root>/db; keep on local disk)")
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--suite", default="main", choices=sorted(A.SUITES),
                    help="main: the frozen protocol; epfy: the earlier EPF portfolio, 5 markets (protocol/arms.py)")
    ap.add_argument("--cells", default="")
    ap.add_argument("--methods", default="")
    ap.add_argument("--arms", default="")
    ap.add_argument("--max-items", type=int, default=0)
    a = ap.parse_args()
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    frozen = OUT_SUITE[a.suite]
    if not a.pilot and os.path.exists(frozen) and digest(json.load(open(frozen))) != digest(build(a.suite)):
        raise SystemExit(f"the protocol changed since it was frozen: run  python -m protocol.freeze --suite {a.suite}")
    root = a.root or default_root(a.suite, a.pilot)
    dbdir = a.db_dir or os.path.join(root, "db")
    for d in ("claims", "done", "logs"):
        os.makedirs(os.path.join(root, d), exist_ok=True)
    os.makedirs(dbdir, exist_ok=True)
    out = os.path.join(root, "logs", f"w{a.worker}.jsonl")

    def log(rec):
        rec["worker"], rec["time"] = a.worker, round(time.time())
        with open(out, "a") as f:
            f.write(json.dumps(compact(rec), separators=(",", ":")) + "\n")

    def claim(item_id):
        p = os.path.join(root, "claims", h(item_id))
        try:
            fd = os.open(p, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, f"{a.worker} {item_id}".encode())
            os.close(fd)
            return True
        except FileExistsError:
            return open(p).read().split(" ")[0] == str(a.worker)

    done = lambda key: os.path.exists(os.path.join(root, "done", h(key)))

    def mark(key):
        with open(os.path.join(root, "done", h(key)), "w") as f:
            f.write(key)

    n = 0
    for kind, item in work_items(a):
        item_id = f"baseline|{item}" if kind == "baseline" else item.id
        if done(item_id) or not claim(item_id):
            continue
        t0 = time.time()
        if kind == "baseline":
            run_baseline(item, a, log)
        else:
            run_study(item, a, log, dbdir, done, mark)
        mark(item_id)
        print(f"done {item_id} ({time.time() - t0:.0f}s)", flush=True)
        n += 1
        if a.max_items and n >= a.max_items:
            break


# ----------------------------------------------------------------------------- baseline
def run_baseline(cell, a, log):
    prob = PR.build(cell)
    final = S.FINAL_SEEDS[:PILOT["final_seeds"]] if a.pilot else S.FINAL_SEEDS
    for blk in prob.blocks:
        if prob.linear_baseline:
            r = T.two_stage_linear(prob, blk)
            log(dict(stage="baseline", cell=cell, block=blk.name, kind="least_squares", seed=None, **r))
            continue
        best = None
        for lr in (1e-3, 1e-2, 1e-1):
            v = statistics.mean(T.two_stage_mlp(prob, blk, lr, sd)["val"] for sd in S.guard("select", S.SELECT_SEEDS[:5]))
            if best is None or v < best[1]:
                best = (lr, v)
        for sd in S.guard("final", final):
            r = T.two_stage_mlp(prob, blk, best[0], sd)
            log(dict(stage="baseline", cell=cell, block=blk.name, kind="mse_mlp", lr=best[0], seed=sd, **r))


# ----------------------------------------------------------------------------- study
def run_study(st, a, log, dbdir, done, mark):
    prob = PR.build(st.cell)
    arm = A.ARM[st.arm]
    checkpoints = st.checkpoints
    n_random = A.N_RANDOM_TRIALS
    final_seeds = S.FINAL_SEEDS
    if a.pilot:
        checkpoints = (PILOT["trials"],) if len(checkpoints) == 1 else (PILOT["trials"], PILOT["trials_long"])
        n_random, final_seeds = PILOT["random"], S.FINAL_SEEDS[:PILOT["final_seeds"]]
    hs = h(st.id)
    study = optuna.create_study(study_name=st.id, storage=f"sqlite:///{os.path.join(dbdir, hs + '.db')}",
                                direction="minimize", load_if_exists=True,
                                sampler=optuna.samplers.TPESampler(seed=int(hs[:8], 16), n_startup_trials=n_random))
    for t in study.get_trials(deepcopy=False, states=(TS.RUNNING,)):     # left over by an interrupted worker
        study._storage.set_trial_state_values(t._trial_id, state=TS.FAIL)
    base = dict(study=st.id, cell=st.cell, method=st.method, arm=st.arm, rep=st.rep)

    def run(params, seed, role, stage, trial=None, diag=False, pert=None, extra=None):
        """Train on every block of the cell; returns (mean validation regret over the blocks, seconds, calls per
        update). Search runs are not logged one by one (their per-seed values go into the trial record); final and
        sensitivity runs are, one record per block."""
        S.guard(role, [seed])
        o = A.opts(arm, params["tn"], params.get("clip"), params.get("fix"), params.get("kappa_rel"))
        vals, sec, calls = [], 0.0, []
        for blk in prob.blocks:
            r = T.train_run(prob, blk, st.method, o, params["lr"], pert if pert is not None else params["pert"], seed,
                            lam=params.get("lam", 0.0), diag=diag)
            vals.append(r["val"])
            sec += r["sec"]
            calls.append(r["calls_per_update"])
            if stage != "search":
                rec = dict(base, stage=stage, trial=trial, seed=seed, block=blk.name, val=r["val"], test=r["test"],
                           calls=r["calls_per_update"], sec=r["sec"])
                if pert is not None:
                    rec["pert"] = pert
                if diag:
                    rec["diag"] = r["diag"]
                rec.update(extra or {})
                log(rec)
        return statistics.mean(vals), sec, statistics.mean(calls)

    def objective(trial):
        p = dict(lr=trial.suggest_float("lr", *A.LR_RANGE, log=True),
                 pert=trial.suggest_float("pert", *A.PERT_RANGE, log=True),
                 tn=trial.suggest_categorical("tn", list(A.TARGET_NORM)))
        if arm.name in ("R", "Rk", "Rkw"):
            p["clip"] = trial.suggest_categorical("clip", [False, True])
            p["fix"] = trial.suggest_categorical("fix", [False, True])
        if arm.name in A.KAPPA_RANGE:
            p["kappa_rel"] = trial.suggest_float("kappa_rel", *A.KAPPA_RANGE[arm.name], log=True)
        if arm.ref == "l2p":
            p["lam"] = trial.suggest_float("lam", *A.LAM_RANGE, log=True)
        lo, hi = A.HALVING
        sel = S.guard("select", S.SELECT_SEEDS[:hi])
        vals, sec, calls = [], 0.0, []

        def seeds(sds):
            nonlocal sec
            for sd in sds:
                v, t_, c_ = run(p, sd, "select", "search", trial.number)
                vals.append(v)
                sec += t_
                calls.append(c_)
        seeds(sel[:lo])
        m3 = statistics.mean(vals)
        trial.set_user_attr("m3", m3)
        trial.report(m3, lo)
        prior = [t.user_attrs["m3"] for t in study.get_trials(deepcopy=False, states=(TS.COMPLETE, TS.PRUNED))
                 if "m3" in t.user_attrs]
        rec = dict(base, stage="trial", trial=trial.number, params=p, m3=m3)
        if prior and m3 > statistics.median(prior):
            log(dict(rec, pruned=True, vals=vals, sec=sec, calls=statistics.mean(calls)))
            raise optuna.TrialPruned()
        seeds(sel[lo:])
        m10 = statistics.mean(vals)
        log(dict(rec, pruned=False, value=m10, vals=vals, sec=sec, calls=statistics.mean(calls)))
        return m10

    def finished():
        return sorted(study.get_trials(deepcopy=False, states=(TS.COMPLETE, TS.PRUNED)), key=lambda t: t.number)

    def params_of(t):
        return dict(t.params)

    best_prev = None
    best_first = None
    for T_ in checkpoints:
        nf = len(finished())
        if nf < T_:
            study.optimize(objective, n_trials=T_ - nf)
        first = finished()[:T_]
        completed = [t for t in first if t.state == TS.COMPLETE]
        bt = min(completed, key=lambda t: t.value)
        best_first = best_first or bt
        key = f"{st.id}|final{T_}"
        if not done(key):
            if best_prev is not None and bt.number == best_prev.number:
                log(dict(base, stage="final_same", checkpoint=T_, trial=bt.number, same_as_checkpoint=checkpoints[0],
                         params=params_of(bt), search_val=bt.value, n_finished=len(first), n_completed=len(completed)))
            else:
                for sd in final_seeds:
                    run(params_of(bt), sd, "final", "final", bt.number, diag=True, extra={"checkpoint": T_})
                log(dict(base, stage="final_done", checkpoint=T_, trial=bt.number, params=params_of(bt),
                         search_val=bt.value, n_finished=len(first), n_completed=len(completed)))
            mark(key)
        best_prev = bt
    key = f"{st.id}|sens"
    if st.rep == 0 and not done(key):
        p = params_of(best_first)
        lo, hi = A.PERT_RANGE
        k = PILOT["sens_points"] if a.pilot else A.SENS_GRID
        grid = [lo * (hi / lo) ** (i / (k - 1)) for i in range(k)]
        seeds = S.SENS_SEEDS[:PILOT["sens_seeds"]] if a.pilot else S.SENS_SEEDS
        for pv in grid:
            for sd in seeds:
                run(p, sd, "sensitivity", "sens", best_first.number, pert=pv)
        mark(key)


if __name__ == "__main__":
    main()
