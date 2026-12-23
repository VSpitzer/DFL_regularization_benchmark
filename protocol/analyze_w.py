"""Analysis of the epfyw suite: the regret-weighted fix for DBB (arm A2w) on the epfy cells at L = 10 and 100, paired
by (study index, seed) with the epfy suite's A0, A2, A1 and R runs of the same cells.

    python -m protocol.analyze_w results/protocol_epfy_results.jsonl.gz results/protocol_epfyw_results.jsonl.gz \\
        --out results/analysis_epfyw

    python -m protocol.analyze_w results/protocol_epfm_results.jsonl.gz --out results/analysis_epfm
(the epfm suite: A0, A2 and A2w of the multi-futures portfolio, one file)

    python -m protocol.analyze_w results/protocol_epfy_results.jsonl.gz results/protocol_epfyk_results.jsonl.gz \\
        --out results/analysis_epfyk
(the epfyk suite: clipping with a searched radius, all three methods)

    python -m protocol.analyze_w results/protocol_epfy_results.jsonl.gz results/protocol_epfyk_results.jsonl.gz \\
        results/protocol_epfykw_results.jsonl.gz --out results/analysis_epfykw
(the epfykw suite: the radius searched over [0.001, 10], against epfy and epfyk)

Writes cells_w.csv (per contrast and cell: ratio of mean test regrets, 95% bootstrap CI, median ratio, paired
Wilcoxon, Holm over the cells of the contrast, verdict as in protocol/analyze.py), summary_w.csv (geometric mean over
cells with bootstrap CI, counts, worst cell) and params_w.csv (configurations selected at 64 trials).
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from protocol import analyze as AN

CONTRASTS = [("A2w", "A0"), ("A2w", "A2"), ("A2", "A0"), ("A1", "A0"), ("R", "A0"), ("A2w", "R"),
             # epfyk: clipping with a searched radius, against A0 and against the same arm with kappa = 1
             ("A1k", "A0"), ("A3k", "A0"), ("Rk", "A0"), ("A3", "A0"),
             ("A1k", "A1"), ("A3k", "A3"), ("Rk", "R"),
             # epfykw: the wide radius range, against A0, the kappa = 1 arms, R and the narrow range (if given)
             ("A1kw", "A0"), ("A3kw", "A0"), ("Rkw", "A0"), ("A1kw", "A1"), ("A3kw", "A3"), ("Rkw", "R"),
             ("A1kw", "A1k"), ("A3kw", "A3k"), ("Rkw", "Rk"), ("A3kw", "R")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+", help="exported results; the cells are those of the last file")
    ap.add_argument("--out", default="results/analysis_epfyw")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    recs = []
    for f in a.files[:-1]:
        recs += AN.load(f)[1]
    _, new = AN.load(a.files[-1])
    studied = [r for r in new if "study" in r]
    cells = sorted({r["cell"] for r in studied})
    methods = sorted({r["method"] for r in studied})
    new_arms = {r["arm"] for r in studied}
    keep = [r for r in recs if r.get("cell") in cells and r.get("method") in methods]
    runs = AN.per_run(AN.final_table(keep + new))
    count = runs.groupby(["cell", "method", "arm"]).size()
    rows = []
    for meth in methods:
        for x, b in CONTRASTS:
            if x not in new_arms and b not in new_arms:
                continue
            for c in cells:
                # both arms present, and the suite's own arms complete (30 final runs)
                if any(count.get((c, meth, arm), 0) < (30 if arm in new_arms else 1) for arm in (x, b)):
                    continue
                m = AN.paired(runs, c, meth, x, base=b)
                bs = AN.boot_ratio(m)
                p = wilcoxon(m.test, m.test_b).pvalue if (m.test != m.test_b).any() else 1.0
                rows.append(dict(method=meth, contrast=f"{x}/{b}", cell=c, ratio=m.test.mean() / m.test_b.mean(),
                                 lo=np.quantile(bs, .025), hi=np.quantile(bs, .975),
                                 med=m.test.median() / m.test_b.median(), p=p,
                                 rb=AN.rank_biserial(m.test, m.test_b), regret_a=m.test.mean() * 100,
                                 regret_b=m.test_b.mean() * 100, n=len(m), boot=bs))
    t = pd.DataFrame(rows)
    t["p_holm"] = t.groupby(["method", "contrast"]).p.transform(lambda p: AN.holm(p.values))

    def mark(r):
        if r.p_holm >= 0.05 or abs(r.ratio - 1) < AN.NO_EFFECT:
            return "="
        if np.sign(r.rb) != np.sign(1 - r.ratio):
            return "~"
        return "+" if r.ratio < 1 else "-"
    t["mark"] = t.apply(mark, axis=1)
    summ = []
    for (meth, con), g in t.groupby(["method", "contrast"], sort=False):
        bs = np.exp(np.mean([np.log(b) for b in g.boot], axis=0))
        summ.append(dict(method=meth, contrast=con, geo=float(np.exp(np.log(g.ratio).mean())),
                         lo=np.quantile(bs, .025), hi=np.quantile(bs, .975), better=int((g.mark == "+").sum()),
                         same=int((g.mark == "=").sum()), mixed=int((g.mark == "~").sum()),
                         worse=int((g.mark == "-").sum()), worst=g.ratio.max(), cells=len(g)))
    S = pd.DataFrame(summ)
    t.drop(columns="boot").to_csv(os.path.join(a.out, "cells_w.csv"), index=False)
    S.to_csv(os.path.join(a.out, "summary_w.csv"), index=False)
    sel = [r for r in keep + new if r.get("stage") in ("final_done", "final_same") and r.get("checkpoint") == 64
           and (r["arm"] in new_arms or r["arm"] in ("A0", "A2"))]
    P = pd.DataFrame([dict(cell=r["cell"], method=r["method"], arm=r["arm"], rep=r["rep"], **r["params"])
                      for r in sel])
    P.to_csv(os.path.join(a.out, "params_w.csv"), index=False)
    pd.set_option("display.width", 200)
    print(S.round(3).to_string(index=False))
    print(t.drop(columns="boot").round(3).to_string(index=False))
    P["lpert"], P["llr"] = np.log10(P.pert), np.log10(P.lr)
    cols = ["lpert", "llr", "tn"] + (["kappa_rel"] if "kappa_rel" in P else [])
    print(P.groupby(["method", "arm"])[cols].median().round(2))


if __name__ == "__main__":
    main()
