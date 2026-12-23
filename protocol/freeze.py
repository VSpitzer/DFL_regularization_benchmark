"""Freeze the protocol: writes protocol/frozen_protocol.json and its sha256, and prints the study / run counts.

    python -m protocol.freeze            # from the repository root; --check compares with the committed file
"""
import argparse
import collections
import hashlib
import json
import os

from . import arms as A
from . import seeds as S
from . import cells as CF
from . import problems as PR
from . import trainer as T

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "frozen_protocol.json")
OUT_SUITE = {"main": OUT, "epfy": os.path.join(HERE, "frozen_epfy.json"),
             "epfyw": os.path.join(HERE, "frozen_epfyw.json"), "epfm": os.path.join(HERE, "frozen_epfm.json"),
             "epfyn": os.path.join(HERE, "frozen_epfyn.json"), "spx": os.path.join(HERE, "frozen_spx.json"),
             "ff12": os.path.join(HERE, "frozen_ff12.json"), "ff12v": os.path.join(HERE, "frozen_ff12v.json"),
             "epfyk": os.path.join(HERE, "frozen_epfyk.json"), "epfykw": os.path.join(HERE, "frozen_epfykw.json")}


def n_blocks(cell):
    return PR.ELEC_BLOCKS if A.family(cell) == "elec" else 1


def expected_runs(st):
    """Training runs of a study: search (successive halving: every trial on 3 seeds, about half completed on 10),
    final re-training at each checkpoint, sensitivity curve (first study only); times the data blocks."""
    lo, hi = A.HALVING
    search = st.checkpoints[-1] * (lo + (hi - lo) / 2)
    final = len(S.FINAL_SEEDS) * len(st.checkpoints)
    sens = A.SENS_GRID * len(S.SENS_SEEDS) if st.rep == 0 else 0
    b = n_blocks(st.cell)
    return dict(search=search * b, final=final * b, sens=sens * b)


def build(suite="main"):
    sts = A.studies(suite)
    ids = [s.id for s in sts]
    assert len(ids) == len(set(ids)), "duplicate study ids"
    runs = collections.Counter()
    by_family = collections.Counter()
    for s in sts:
        for k, v in expected_runs(s).items():
            runs[k] += v
        by_family[A.family(s.cell)] += 1
    return {
        "search_space": {"lr": list(A.LR_RANGE), "pert": list(A.PERT_RANGE), "target_norm": list(A.TARGET_NORM),
                         "kappa": A.KAPPA, "lam_C2l": list(A.LAM_RANGE), "epochs": A.EPOCHS},
        "tuning": {"optimizer": "TPE (Optuna)", "n_trials": A.N_TRIALS, "n_trials_long": A.N_TRIALS_LONG,
                   "n_random": A.N_RANDOM_TRIALS, "halving": list(A.HALVING), "studies": A.N_STUDIES,
                   "sens_grid": A.SENS_GRID},
        "seeds": {"select": list(S.SELECT_SEEDS), "final": list(S.FINAL_SEEDS), "sensitivity": list(S.SENS_SEEDS),
                  "diag_subset_seed": S.DIAG_SUBSET_SEED},
        "trainer": {"dpo_samples": T.N_SAMPLES, "geom_steps": T.GEOM_STEPS, "diag_epochs": list(T.DIAG_EPOCHS),
                    "diag_n": T.DIAG_N, "diag_var_draws": T.DIAG_VAR_DRAWS},
        "electricity": {"market": CF.ELEC_MARKET, "blocks": PR.ELEC_BLOCKS,
                        "days": [PR.ELEC_TRAIN, PR.ELEC_VAL, PR.ELEC_TEST, PR.ELEC_STEP], "lots": PR.ELEC_K,
                        "cost_quantile": PR.ELEC_COST_QUANTILE},
        "arms": [dict(vars(a), methods=list(a.methods), families=list(a.families), checkpoints=list(a.checkpoints))
                 for a in A.ARMS],
        "cells": list(A.CELLS),
        "counts": {"studies": len(sts), "studies_by_family": dict(by_family),
                   "runs_search_approx": int(runs["search"]), "runs_final": int(runs["final"]),
                   "runs_sens": int(runs["sens"]), "runs_total_approx": int(sum(runs.values()))},
        "studies": ids,
    } if suite == "main" else _build_suite(suite, sts, ids, runs, by_family)


def _build_suite(suite, sts, ids, runs, by_family):
    """Frozen config of an extra suite: the shared settings + the suite's own problem description and cells."""
    cfg = build("main")
    for k in ("electricity", "studies", "counts", "cells"):
        cfg.pop(k)
    cfg.update(suite=suite, cells=list(A.SUITES[suite]), studies=ids,
               problem={"name": "epfy (benchmarks/epf.py epf_year_problem)", "markets": list(A.EPFY_MARKETS),
                        "leverage": [1, 10, 100], "split": "last 3 x 364 days: 2 years train, alternating weeks of "
                        "the third for validation (even) and test (odd)", "regret": "aggregate", "blocks": 1},
               counts={"studies": len(sts), "studies_by_family": dict(by_family),
                       "runs_search_approx": int(runs["search"]), "runs_final": int(runs["final"]),
                       "runs_sens": int(runs["sens"]), "runs_total_approx": int(sum(runs.values()))})
    sel = A.SUITE_ARMS.get(suite)
    if isinstance(sel, tuple):
        cfg["arms"] = list(sel)
        cfg["methods"] = list(A.SUITE_METHODS.get(suite, A.METHODS))
        cfg["checkpoints"] = [A.N_TRIALS]
    if suite == "epfyn":
        cfg["problem"].update(name="epfy with 6 (four-hour blocks) and 24 (hourly) items (protocol/problems.py "
                              "epfy_items_data); features, strike and split as epfy", items=[6, 24])
    if suite == "spx":
        cfg["problem"] = dict(name="spx (protocol/problems.py spx_problem_data): the leveraged portfolio on S&P 500 data",
                              stocks=list(PR.SPX_STOCKS), costs="next-day returns (%); index future: L * (index "
                              "return - 84th percentile of the training days' index returns)", lots=PR.ELEC_K,
                              leverage=[1, 10, 100], train="2010-2019",
                              validation_test="2020-2022, even / odd weeks", data="SP500_prices/ (skfolio 1.17.11)")
    if suite == "ff12":
        cfg["problem"] = dict(name="ff12 (protocol/problems.py ff12_problem_data): the leveraged portfolio on the "
                              "Fama-French 12 industry portfolios (daily, value-weighted)",
                              costs="next-day industry returns (%); market future: L * (Mkt-RF - 84th percentile of "
                              "the training days' Mkt-RF)", lots=PR.ELEC_K, leverage=[1, 10, 100],
                              periods=PR.FF_PERIODS, data_sha256=PR.ff_files_sha256())
    if suite == "ff12v":
        cfg["problem"] = dict(name="ff12v (protocol/problems.py ff12v_problem_data): the leveraged portfolio on the "
                              "weekly realized volatilities of the Fama-French 12 industry portfolios",
                              costs="next week's realized volatility (annualised %); market variance swap: L * (market "
                              "realized volatility - 84th percentile of the training weeks)", lots=PR.ELEC_K,
                              leverage=[1, 10, 100], periods=PR.FF12V_PERIODS, data_sha256=PR.ff_files_sha256())
    if suite == "epfm":
        cfg["problem"].update(name="epfm (protocol/problems.py epfm_problem_data): epfy with three futures lots",
                              futures=[dict(hours=list(h), strike_quantile=q, leverage_x_L=k)
                                       for h, q, k in PR.EPFM_FUTURES])
        cfg["problem"]["leverage"] = [10, 100]
    if sel == "kappa":
        cfg["arms"] = [dict(vars(a), methods=list(a.methods), families=list(a.families),
                            checkpoints=list(a.checkpoints)) for a in A.KAPPA_ARMS]
        cfg["kappa"] = dict(rule="kappa = k * mean training cost norm (after target normalization)",
                            k_range=list(A.KAPPA_REL_RANGE), k_search="log-uniform")
    if sel == "kappaw":
        cfg["arms"] = [dict(vars(a), methods=list(a.methods), families=list(a.families),
                            checkpoints=list(a.checkpoints)) for a in A.KAPPA_ARMS_WIDE]
        cfg["kappa"] = dict(rule="kappa = k * mean training cost norm (after target normalization)",
                            k_range=list(A.KAPPA_REL_RANGE_WIDE), k_search="log-uniform")
    if sel == "extra":
        cfg["arms"] = [dict(vars(a), methods=list(a.methods), families=list(a.families),
                            checkpoints=list(a.checkpoints)) for a in A.EXTRA_ARMS]
        cfg["problem"]["leverage"] = sorted({int(c.split("_L")[1]) for c in A.SUITES[suite]})
    return cfg


def digest(cfg):
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="fail if the committed file differs from the code")
    ap.add_argument("--suite", default="main", choices=sorted(A.SUITES))
    a = ap.parse_args()
    OUT = OUT_SUITE[a.suite]
    cfg = build(a.suite)
    d = digest(cfg)
    if a.check:
        old = json.load(open(OUT))
        if digest(old) != d:
            raise SystemExit("protocol changed since it was frozen: " + OUT)
        print("frozen protocol matches", d[:12])
        return
    json.dump(cfg, open(OUT, "w"), indent=1, sort_keys=True)
    open(OUT + ".sha256", "w").write(d + "\n")
    c = cfg["counts"]
    print(f"studies {c['studies']} {c['studies_by_family']}")
    print(f"runs: search ~{c['runs_search_approx']}, final {c['runs_final']}, sensitivity {c['runs_sens']}, "
          f"total ~{c['runs_total_approx']}")
    print("sha256", d)


if __name__ == "__main__":
    main()
