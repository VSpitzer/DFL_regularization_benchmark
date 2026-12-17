"""Figures for the two-failure-mode version of the article.

fig_collapse.pdf   Delta against ||theta|| / ||delta|| for every standard-method run of the benchmarks (collapse.csv)
fig_prop_check.pdf numerical check of the proposition (check_prop.json)
    python make_figures.py
"""
import json, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
INK, MUTED, GRID = "#222222", "#6b6b6b", "#e6e6e6"
RAMP = ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0e3d7e"]          # ordinal blue: perturbation scale
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": 0.6, "legend.frameon": False, "pdf.fonttype": 42})


def style(ax):
    ax.grid(True, color=GRID, lw=0.5, zorder=0)
    ax.tick_params(length=2, width=0.5)


# ---------------------------------------------------------------- collapse
d = pd.read_csv(os.path.join(HERE, "collapse.csv"))
d = d[d.ratio > 0]
perts = [0.1, 0.5, 1.0, 2.0, 10.0]
fig, axes = plt.subplots(2, 3, figsize=(5.5, 3.3), sharey=True)
xl = {"SPO": r"$\alpha\|\theta\| / \|\bar\theta\|$", "DPO": r"$\|\theta\| / (\epsilon\sqrt{n})$",
      "DBB": r"$B\|\theta\| / (\beta\|\bar\theta\|)$"}
for i, (p, pn) in enumerate((("sp", "Shortest path"), ("knapsack", "Knapsack"))):
    for j, M in enumerate(("SPO", "DPO", "DBB")):
        ax = axes[i, j]; style(ax)
        g = d[(d.problem == p) & (d.method == M)]
        for k, a in enumerate(perts):
            h = g[g.pert == a]
            ax.scatter(h.ratio, h.delta, s=1.2, color=RAMP[k], alpha=0.35, lw=0, rasterized=True, zorder=2,
                       label=f"{a:g}" if (i, j) == (0, 0) else None)
        bins = np.geomspace(g.ratio.min(), g.ratio.max(), 25)
        mid = np.sqrt(bins[1:] * bins[:-1])
        med = [g.delta[(g.ratio >= lo) & (g.ratio < hi)].median() if ((g.ratio >= lo) & (g.ratio < hi)).sum() >= 20 else np.nan
               for lo, hi in zip(bins[:-1], bins[1:])]
        ax.plot(mid, med, color=INK, lw=1.2, zorder=3)
        ax.set_xscale("log")
        if i == 0:
            ax.set_title(M, fontsize=8, color=INK)
        if i == 1:
            ax.set_xlabel(xl[M])
        if j == 0:
            ax.set_ylabel(f"{pn}\n" + r"$\Delta$")
leg = axes[0, 0].legend(title="perturbation scale", fontsize=6, title_fontsize=6, markerscale=5, loc="upper right",
                        handletextpad=0.2, borderaxespad=0.2)
for t in leg.get_texts():
    t.set_color(INK)
fig.tight_layout(pad=0.4, w_pad=0.6, h_pad=0.6)
fig.savefig(os.path.join(HERE, "fig_collapse.pdf"), dpi=300)
fig.savefig(os.path.join(HERE, "fig_collapse.png"), dpi=160)

# ---------------------------------------------------------------- proposition check
c = json.load(open(os.path.join(HERE, "check_prop.json")))
r = pd.DataFrame(c["three_vertex"]["rows"])
fig, axes = plt.subplots(1, 3, figsize=(5.5, 1.9))
ax = axes[0]; style(ax)
ax.fill_between(r.t, r.lower, r.upper, color="#cce3fd", lw=0, zorder=1, label="bounds")
ax.plot(r.t, r.p, color=BLUE, lw=1.5, marker="o", ms=2.5, zorder=3, label="measured")
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_ylim(1e-4, 1.2)
ax.set_xlabel(r"$t = \eta(\theta)/\epsilon$"); ax.set_ylabel(r"$P(f(\theta+\epsilon Z) \neq f(\theta))$")
ax.set_title("(a) decision change, three-vertex", fontsize=7, color=INK)
ax.legend(fontsize=6, loc="lower left")
ax = axes[1]; style(ax)
ax.plot(r.t, r.tr_orig, color=ORANGE, lw=1.5, label="uncorrected")
ax.plot(r.t, r.tr_cv, color=BLUE, lw=1.5, label="control variate")
ax.axhline(r.floor.iloc[0], color=MUTED, lw=0.8, ls="--", label=r"$n c_0^2/\epsilon^2$")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel(r"$t = \eta(\theta)/\epsilon$"); ax.set_ylabel("trace of covariance")
ax.set_title("(b) DPO estimator, three-vertex", fontsize=7, color=INK)
ax.legend(fontsize=6, loc="lower left")
ax = axes[2]; style(ax)
for prob, col, nm in (("knapsack", BLUE, "knapsack"), ("sp", AQUA, "shortest path")):
    q = pd.DataFrame(c[prob])
    ax.plot(q.s, q.tr_orig_over_floor, color=col, lw=1.5, marker="o", ms=2.5, label=f"{nm}, uncorrected")
    ax.plot(q.s, q.tr_cv_over_floor.clip(lower=1e-9), color=col, lw=1.5, ls=":", marker="o", ms=2.5,
            label=f"{nm}, control variate")
ax.axhline(1.0, color=MUTED, lw=0.8, ls="--")
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_ylim(1e-9, 5)
ax.set_xlabel(r"$\|\theta\| / (\epsilon\sqrt{n})$"); ax.set_ylabel(r"trace / $(n c_0^2/\epsilon^2)$")
ax.set_title("(c) DPO, benchmarks", fontsize=7, color=INK)
from matplotlib.lines import Line2D
ax.legend(handles=[Line2D([], [], color=BLUE, lw=1.5, label="knapsack"), Line2D([], [], color=AQUA, lw=1.5, label="shortest path"),
                   Line2D([], [], color=MUTED, lw=1.2, label="uncorrected"), Line2D([], [], color=MUTED, lw=1.2, ls=":", label="control variate")],
          fontsize=5.5, loc="lower left", handlelength=1.8)
fig.tight_layout(pad=0.4, w_pad=0.8)
fig.savefig(os.path.join(HERE, "fig_prop_check.pdf"), dpi=300)
fig.savefig(os.path.join(HERE, "fig_prop_check.png"), dpi=160)
