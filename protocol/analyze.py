"""Analysis of the protocol 'options as hyperparameters, with mechanism ablations' (section 5).

    python -m protocol.analyze results/protocol_results.jsonl.gz [--out results/analysis]   (or: python protocol/analyze.py ...)
    python -m protocol.analyze results/protocol_epfy_results.jsonl.gz --out results/analysis_epfy
    python -m protocol.analyze results/protocol_epfyn_results.jsonl.gz --out results/analysis_epfyn
    python -m protocol.analyze results/protocol_spx_results.jsonl.gz --out results/analysis_spx
    python -m protocol.analyze results/protocol_ff12_results.jsonl.gz --out results/analysis_ff12
    python -m protocol.analyze results/protocol_ff12v_results.jsonl.gz --out results/analysis_ff12v
(the epfy suite: one family, so no predictor test; cells are reported per market and leverage)

Reads the exported results (protocol/export.py) and writes CSV and JSON tables (bestsofar.json: TPE best-so-far curves):
  cells.csv         per cell x method x arm: mean / median test regret (%), ratio to A0, Wilcoxon (Holm within the
                    protocol family), rank-biserial effect size, verdict (+ / = / -; a difference < 1% is '='),
                    equivalence CI, diverging seeds, least-squares baseline and failure flag, between-study spread
  primary.json      per method x family x arm: geometric-mean ratio over cells + 95% bootstrap CI (studies and
                    seeds resampled within each cell), worst-case cell ratio, mixed-effects estimate (arm fixed;
                    cell random intercept, TPE study and chronological block as variance components)
  contrasts.json    attribution contrasts A4-A0, A2-A4, A3-A2, A2-C1, A3-A1, C3-A2, A0s-A0 (DPO matched calls)
  budget.json       R@64 vs A0@128, R@128 vs R@64, A0@128 vs A0@64; best-so-far validation curves
  noharm.csv        equivalence (+/-2%) on SPO+ / DBB shortest path and knapsack
  sensitivity.csv   width of the near-optimal region (perturbation scales within 10% of the best), per arm
  diagnostics.csv   diagnostics per method x family x arm (epochs 1, 5, 30) and D1, D2 per cell x method
  predictor.json    (+ predictors.csv: D1, D2 per cell x method) leave-one-family-out regression of log(A1/A0), log(A2/A0) on D1, D2
  profiles.json     Dolan-More performance profiles per method
  compute.csv       solver calls per update per method x family x arm
Regret ratios use the mean over the 30 fresh runs (3 studies x 10 seeds; the electricity portfolio averages its 3
blocks per run). Runs are paired across arms by (study index, seed, block).
"""
import argparse
import collections
import gzip
import json
import math
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, spearmanr, rankdata

FAM4 = {"vertex3": "X-vertex", "vertex12": "X-vertex", "sp": "shortest path", "knapsack": "knapsack",
        "elec": "electricity", "epfy": "epfy portfolio", "epfm": "epfm portfolio",
        "epfy6": "epfy 6 items", "epfy24": "epfy 24 items", "spx": "S&P 500 portfolio", "ff12": "FF12 portfolio", "ff12v": "FF12 volatility"}
FAM3 = {"vertex3": "X-vertex", "vertex12": "X-vertex", "sp": "benchmarks", "knapsack": "benchmarks",
        "elec": "electricity", "epfy": "epfy portfolio", "epfm": "epfm portfolio",
        "epfy6": "epfy 6 items", "epfy24": "epfy 24 items", "spx": "S&P 500 portfolio", "ff12": "FF12 portfolio", "ff12v": "FF12 volatility"}
FAMS = ("X-vertex", "shortest path", "knapsack", "electricity")
METHODS = ("SPO", "DPO", "DBB")
ARMS = ("A1", "A2", "A3", "A4", "A0s", "C1", "C2n", "C2l", "C3", "R")
EPS = 1e-4          # floor on a regret (fraction) before a log ratio: a run with zero regret
NO_EFFECT = 0.01    # a difference below 1% is not described as an effect
MARGIN = 0.02       # no-harm equivalence margin
B = 2000            # bootstrap replicates
rng = np.random.default_rng(12345)


def load(path):
    with gzip.open(path, "rt") as f:
        manifest = json.loads(f.readline())
        recs = [json.loads(l) for l in f]
    for r in recs:
        if "study" in r:
            c, m, a, rep = r["study"].split("|")
            r.update(cell=c, method=m, arm=a, rep=int(rep[3:]))
    return manifest, recs


def final_table(recs):
    """Fresh-seed runs: one row per (cell, method, arm, budget, rep, seed, block); budget 64 for every arm, 128
    for A0 and R (a checkpoint that kept the 64-trial choice reuses its runs)."""
    rows = [dict(cell=r["cell"], method=r["method"], arm=r["arm"], rep=r["rep"], ck=r["checkpoint"], seed=r["seed"],
                 block=r["block"], test=r["test"], val=r["val"], calls=r["calls"], trial=r["trial"])
            for r in recs if r["stage"] == "final"]
    df = pd.DataFrame(rows)
    same = [(r["cell"], r["method"], r["arm"], r["rep"]) for r in recs if r["stage"] == "final_same"]
    extra = []
    for key in same:
        sub = df[(df.cell == key[0]) & (df.method == key[1]) & (df.arm == key[2]) & (df.rep == key[3]) & (df.ck == 64)]
        extra.append(sub.assign(ck=128))
    if extra:
        df = pd.concat([df] + extra, ignore_index=True)
    df["family"] = df.cell.str.split(":").str[0].map(FAM4)
    df["fam3"] = df.cell.str.split(":").str[0].map(FAM3)
    return df


def per_run(df):
    """Average the blocks of a run (electricity): one value per (cell, method, arm, ck, rep, seed)."""
    return df.groupby(["cell", "method", "arm", "ck", "rep", "seed"], as_index=False).agg(
        test=("test", "mean"), val=("val", "mean"), calls=("calls", "mean"))


def paired(runs, cell, method, arm, ck=64, base="A0", base_ck=64):
    a = runs[(runs.cell == cell) & (runs.method == method) & (runs.arm == arm) & (runs.ck == ck)]
    b = runs[(runs.cell == cell) & (runs.method == method) & (runs.arm == base) & (runs.ck == base_ck)]
    m = a.merge(b, on=["rep", "seed"], suffixes=("", "_b"))
    return m.sort_values(["rep", "seed"])


def rank_biserial(x, y):
    d = np.asarray(x) - np.asarray(y)
    d = d[d != 0]
    if len(d) == 0:
        return 0.0
    r = rankdata(np.abs(d))
    return float((r[d < 0].sum() - r[d > 0].sum()) / r.sum())      # > 0: arm better (lower regret)


def boot_ratio(m, n=B):
    """Bootstrap of the ratio of means, resampling studies (rep) then seeds within study, paired."""
    reps = sorted(m.rep.unique())
    by = {r: m[m.rep == r] for r in reps}
    out = np.empty(n)
    for i in range(n):
        num = den = 0.0
        for r in rng.choice(reps, len(reps)):
            s = by[r]
            j = rng.integers(0, len(s), len(s))
            num += s.test.values[j].sum()
            den += s.test_b.values[j].sum()
        out[i] = num / max(den, 1e-12)
    return out


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for k, i in enumerate(o):
        run = max(run, min(1.0, (len(p) - k) * p[i]))
        adj[i] = run
    return adj


def baselines(other):
    b = collections.defaultdict(list)
    for r in other:
        if r["stage"] == "baseline":
            b[r["cell"]].append(r["test"])
    return {c: float(np.mean(v)) for c, v in b.items()}


def cell_table(runs, ls):
    out = []
    for (cell, method), g in runs.groupby(["cell", "method"]):
        cm = g[g.ck == 64]
        med_all = float(np.median(cm.test))
        a0 = cm[cm.arm == "A0"]
        for arm in sorted(cm.arm.unique()):
            x = cm[cm.arm == arm]
            row = dict(cell=cell, method=method, arm=arm, family=FAM4[cell.split(":")[0]],
                       fam3=FAM3[cell.split(":")[0]], mean=float(x.test.mean()), median=float(x.test.median()),
                       ls=ls.get(cell), failed=bool(x.test.mean() > ls.get(cell, np.inf)),
                       study_means=[float(v) for v in x.groupby("rep").test.mean()],
                       diverging=[(int(r.rep), int(r.seed)) for r in x.itertuples() if r.test > 3 * med_all],
                       calls=float(x.calls.mean()), val_cv=float(x.val.std() / max(x.val.mean(), 1e-12)))
            if arm != "A0":
                m = paired(runs, cell, method, arm)
                ratio = m.test.sum() / m.test_b.sum()
                bs = boot_ratio(m, 1000)
                diff = m.test.values - m.test_b.values
                p = float(wilcoxon(m.test, m.test_b).pvalue) if np.any(diff != 0) else 1.0
                row.update(ratio=float(ratio), ci95=[float(np.quantile(bs, .025)), float(np.quantile(bs, .975))],
                           ci90=[float(np.quantile(bs, .05)), float(np.quantile(bs, .95))], p=p,
                           rb=rank_biserial(m.test, m.test_b), delta_pct=float(100 * (ratio - 1)))
            out.append(row)
    # Holm within each protocol family (all arm-vs-A0 tests of the family)
    t = pd.DataFrame(out)
    t["p_holm"] = np.nan
    for fam, idx in t[t.arm != "A0"].groupby("fam3").groups.items():
        t.loc[idx, "p_holm"] = holm(t.loc[idx, "p"].values)

    def verdict(r):
        if r.arm == "A0":
            return ""
        if r.p_holm >= 0.05 or abs(r.ratio - 1) < NO_EFFECT:
            return "="
        return "+" if r.ratio < 1 else "-"
    t["mark"] = t.apply(verdict, axis=1)
    t["equiv"] = t.apply(lambda r: r.arm != "A0" and r.ci90[0] >= 1 - MARGIN and r.ci90[1] <= 1 + MARGIN
                         if isinstance(r.ci90, list) else False, axis=1)
    return t


def family_ratio(runs, method, cells, arm, ck=64, base="A0", base_ck=64, n=B):
    """Geometric mean over cells of the cell ratio of means (arm / base), 95% bootstrap CI (studies, then seeds,
    resampled within each cell), worst-case cell."""
    pts, boots, names = [], [], []
    for c in cells:
        m = paired(runs, c, method, arm, ck, base, base_ck)
        if m.empty:
            continue
        pts.append(m.test.sum() / m.test_b.sum())
        boots.append(boot_ratio(m, n))
        names.append(c)
    if not pts:
        return None
    lg = np.log(np.array(pts))
    bl = np.log(np.vstack(boots)).mean(0)
    k = int(np.argmax(pts))
    return dict(geo=float(np.exp(lg.mean())), ci=[float(np.exp(np.quantile(bl, .025))), float(np.exp(np.quantile(bl, .975)))],
                worst=float(pts[k]), worst_cell=names[k], best=float(min(pts)), n_cells=len(pts),
                cells={c: float(p) for c, p in zip(names, pts)})


def cells_of(runs, fam):
    return sorted(c for c in runs.cell.unique() if FAM4[c.split(":")[0]] == fam)


def mixed(df, method, fam):
    """Mixed-effects model of the per-run log ratio (arm / A0), arm fixed, cell random intercept, TPE study (and
    block) as variance components. Returns exp(coef) and its 95% CI per arm."""
    import statsmodels.formula.api as smf
    sub = df[(df.method == method) & (df.family == fam) & (df.ck == 64)]
    a0 = sub[sub.arm == "A0"][["cell", "rep", "seed", "block", "test"]].rename(columns={"test": "t0"})
    x = sub[sub.arm != "A0"].merge(a0, on=["cell", "rep", "seed", "block"])
    x["y"] = np.log(np.maximum(x.test, EPS) / np.maximum(x.t0, EPS))
    x["study"] = x.cell + "|" + x.arm + "|" + x.rep.astype(str)
    x["blk"] = x.cell + "|" + x.block
    vc = {"study": "0 + C(study)"}
    if fam == "electricity":
        vc["blk"] = "0 + C(blk)"
    import warnings
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = smf.mixedlm("y ~ 0 + C(arm)", x, groups=x["cell"], vc_formula=vc).fit(reml=True)
        ci = fit.conf_int()
        return {k[7:-1]: dict(est=float(np.exp(fit.params[k])), ci=[float(np.exp(ci.loc[k, 0])), float(np.exp(ci.loc[k, 1]))])
                for k in fit.params.index if k.startswith("C(arm)")}
    except Exception as e:  # noqa: BLE001
        return {"error": repr(e)}

CONTRASTS = [("A4", "A0", "DPO", "control variate (DPO)"), ("A2", "A4", "DPO", "length normalization (DPO)"),
             ("A3", "A2", None, "clipping given the fix"), ("A2", "C1", None, "reweighting beyond rescaling"),
             ("A3", "A1", None, "fix given clipping"), ("C3", "A2", "SPO", "geometric margin vs the fix (SPO+)"),
             ("A2", "A0s", "DPO", "fix vs standard at matched solver calls (DPO)"),
             ("A0s", "A0", "DPO", "one extra perturbation sample (DPO)")]


def contrasts(runs):
    out = []
    for a, b, only, what in CONTRASTS:
        for m in ([only] if only else METHODS):
            for fam in FAMS:
                r = family_ratio(runs, m, cells_of(runs, fam), a, base=b, n=1000)
                if r:
                    out.append(dict(contrast=f"{a} vs {b}", meaning=what, method=m, family=fam, **r))
    return out


# ----------------------------------------------------------------------------- the remaining steps
def budget(runs):
    pairs = {"R@64 / A0@128": ("R", 64, "A0", 128), "R@128 / R@64": ("R", 128, "R", 64),
             "A0@128 / A0@64": ("A0", 128, "A0", 64), "R@128 / A0@128": ("R", 128, "A0", 128)}
    return {f"{name}|{m}|{fam}": family_ratio(runs, m, cells_of(runs, fam), a, ck, b, bck, n=1000)
            for name, (a, ck, b, bck) in pairs.items() for m in METHODS for fam in FAMS}


def best_so_far(trials):
    by = collections.defaultdict(list)
    for r in trials:
        by[r["study"]].append(r)
    pts = (8, 16, 24, 32, 48, 64, 96, 128)
    curves, completed = collections.defaultdict(list), []
    for sid, ts in by.items():
        cell, m, arm, _ = sid.split("|")
        ts.sort(key=lambda r: r["trial"])
        best, bs = np.inf, []
        for r in ts:
            if not r["pruned"]:
                best = min(best, r["value"])
            bs.append(best)
        completed.append(np.mean([not r["pruned"] for r in ts]))
        if arm in ("A0", "R") and len(bs) >= 128:
            curves[f"{FAM4[cell.split(':')[0]]}|{m}|{arm}"].append([bs[p - 1] / bs[127] for p in pts])
    return dict(points=pts, halving_completed_median=float(np.median(completed)),
                median_relative_best=[{"key": k, "values": [float(x) for x in np.median(np.array(v), 0)]}
                                      for k, v in sorted(curves.items())])


def sensitivity(sens):
    s = pd.DataFrame([dict(cell=r["cell"], method=r["method"], arm=r["arm"], pert=r["pert"], test=r["test"]) for r in sens])
    g = s.groupby(["cell", "method", "arm", "pert"]).test.mean().reset_index()
    out = []
    for (c, m, a), x in g.groupby(["cell", "method", "arm"]):
        x = x.sort_values("pert")
        near = x.test.values <= 1.10 * x.test.min()
        out.append(dict(cell=c, method=m, arm=a, family=FAM4[c.split(":")[0]], width_decades=0.5 * near.sum(),
                        best_pert=float(x.pert.values[x.test.values.argmin()]),
                        contiguous=bool(np.all(np.diff(np.where(near)[0]) == 1)),
                        curve=";".join(f"{p:.3g}:{t:.5g}" for p, t in zip(x.pert, x.test))))
    return pd.DataFrame(out)


def diagnostics_table(finals_recs):
    rows = []
    for r in finals_recs:
        if r.get("checkpoint") != 64:
            continue
        for e in r.get("diag") or []:
            w, rho, gr, dv = e.get("w_len") or {}, e.get("rho") or {}, e.get("grad") or {}, e.get("dpo_var") or {}
            rows.append(dict(cell=r["cell"], method=r["method"], arm=r["arm"], rep=r["rep"], seed=r["seed"],
                             block=r["block"], epoch=e["epoch"], family=FAM4[r["cell"].split(":")[0]],
                             theta=e.get("theta_norm"), delta=e.get("delta"), dcond=e.get("delta_cond"),
                             wcv=w.get("cv"), wratio=w.get("ratio"), wzero=e.get("w_zero"),
                             rho_below1=rho.get("frac_below_1"), cos_std=gr.get("cos_std"),
                             grad_norm=gr.get("norm"), zero_frac=gr.get("zero_frac"), dpo_var_ratio=dv.get("ratio")))
    return pd.DataFrame(rows)


def predictor_test(D, ct):
    a0 = D[(D.arm == "A0") & (D.epoch <= 5)]
    e1 = a0[a0.epoch == 1].groupby(["cell", "method", "rep", "seed", "block"]).dcond.mean()
    e5 = a0[a0.epoch == 5].groupby(["cell", "method", "rep", "seed", "block"]).dcond.mean()
    wcv = a0.groupby(["cell", "method", "rep", "seed", "block"]).wcv.mean()
    per = pd.DataFrame({"D1": e1 - e5, "D2": wcv}).reset_index()
    P = per.groupby(["cell", "method"])[["D1", "D2"]].mean().reset_index()
    P["family"] = P.cell.str.split(":").str[0].map(FAM4)
    res = {}
    for arm in ("A1", "A2"):
        y = ct[ct.arm == arm][["cell", "method", "ratio"]].copy()
        y["y"] = np.log(y.ratio)
        X = P.merge(y, on=["cell", "method"])
        preds = []
        for fam in FAMS:
            tr, te = X[X.family != fam], X[X.family == fam]
            beta = np.linalg.lstsq(np.c_[np.ones(len(tr)), tr.D1, tr.D2], tr.y, rcond=None)[0]
            preds.append(te.assign(pred=np.c_[np.ones(len(te)), te.D1, te.D2] @ beta, held=fam))
        Q = pd.concat(preds)
        res[arm] = dict(spearman=float(spearmanr(Q.pred, Q.y).statistic), mae=float(np.mean(np.abs(Q.pred - Q.y))),
                        mae_no_effect=float(np.mean(np.abs(Q.y))), n=len(X),
                        per_family={f: dict(spearman=float(spearmanr(g.pred, g.y).statistic),
                                            mae=float(np.mean(np.abs(g.pred - g.y)))) for f, g in Q.groupby("held")})
    return P, res


def profiles(ct):
    taus = [1, 1.05, 1.1, 1.25, 1.5, 2, 3, 5, 10]
    out = {}
    for m in METHODS:
        piv = ct[ct.method == m].pivot_table(index="cell", columns="arm", values="mean")
        piv = piv[[a for a in piv.columns if piv[a].notna().all()]]
        ratios = piv.div(piv.min(axis=1), axis=0)
        out[m] = {a: dict(profile=[float((ratios[a] <= t + 1e-12).mean()) for t in taus], worst=float(ratios[a].max()))
                  for a in piv.columns}
    return dict(taus=taus, methods=out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results", nargs="?", default=os.path.join("results", "protocol_results.jsonl.gz"))
    ap.add_argument("--out", default=os.path.join("results", "analysis"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    w = lambda name, obj: json.dump(obj, open(os.path.join(a.out, name), "w"), indent=1)
    manifest, recs = load(a.results)
    global FAMS
    present = {FAM4[r["cell"].split(":")[0]] for r in recs if r.get("stage") == "final"}
    FAMS = tuple(f for f in ("X-vertex", "shortest path", "knapsack", "electricity", "epfy portfolio", "epfy 6 items",
                                "epfy 24 items", "S&P 500 portfolio", "FF12 portfolio", "FF12 volatility") if f in present)
    df = final_table(recs)
    runs = per_run(df)
    ls = baselines(recs)
    print("cells ...", flush=True)
    ct = cell_table(runs, ls)
    mixed_sig = (ct.arm != "A0") & (ct.p_holm < 0.05) & (np.sign(ct.rb) != np.sign(1 - ct.ratio)) & \
        (abs(ct.ratio - 1) >= NO_EFFECT)
    ct.loc[mixed_sig, "mark"] = "~"          # significant, typical run better but mean worse (or the reverse)
    ct.to_csv(os.path.join(a.out, "cells.csv"), index=False)
    print("primary ...", flush=True)
    prim = {}
    for m in METHODS:
        for fam in FAMS:
            cs = cells_of(runs, fam)
            mx = mixed(df, m, fam)
            for arm in sorted(runs[(runs.method == m) & runs.cell.isin(cs) & (runs.arm != "A0")].arm.unique()):
                r = family_ratio(runs, m, cs, arm, n=1000)
                r["mixed"] = mx.get(arm)
                prim[f"{m}|{fam}|{arm}"] = r
    w("primary.json", prim)
    print("contrasts, budget ...", flush=True)
    w("contrasts.json", contrasts(runs))
    w("budget.json", budget(runs))
    w("bestsofar.json", best_so_far([r for r in recs if r["stage"] == "trial"]))
    nh = ct[ct.method.isin(["SPO", "DBB"]) & ct.family.isin(["shortest path", "knapsack"]) & (ct.arm != "A0")]
    nh[["cell", "method", "arm", "ratio", "ci90", "equiv", "mark"]].to_csv(os.path.join(a.out, "noharm.csv"), index=False)
    print("sensitivity, diagnostics, predictors ...", flush=True)
    sensitivity([r for r in recs if r["stage"] == "sens"]).to_csv(os.path.join(a.out, "sensitivity.csv"), index=False)
    D = diagnostics_table([r for r in recs if r["stage"] == "final"])
    D[D.epoch.isin([1, 5, 30])].groupby(["method", "family", "arm", "epoch"]).mean(numeric_only=True) \
        .drop(columns=["rep", "seed"]).to_csv(os.path.join(a.out, "diagnostics.csv"))
    if len(FAMS) >= 3:                       # leave-one-family-out needs several families (main suite)
        P, res = predictor_test(D, ct)
        P.to_csv(os.path.join(a.out, "predictors.csv"), index=False)
        w("predictor.json", res)
    w("profiles.json", profiles(ct))
    runs.assign(family=runs.cell.str.split(":").str[0].map(FAM4))[runs.ck == 64] \
        .groupby(["method", "arm", "family"]).calls.mean().unstack().to_csv(os.path.join(a.out, "compute.csv"))
    w("manifest.json", {k: v for k, v in manifest.items() if k != "frozen_protocol"})
    print("written to", a.out)


if __name__ == "__main__":
    main()
