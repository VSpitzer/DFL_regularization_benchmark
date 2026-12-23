"""python -m protocol.test_protocol  -- checks the protocol code against the protocol document."""
import torch

from . import arms as A
from . import seeds as S
from . import problems as PR
from . import trainer as T
from .freeze import build


def test_seeds():
    assert S.FINAL_SEEDS == tuple(range(100, 110)) and S.SELECT_SEEDS == tuple(range(10))
    S.guard("final", range(100, 110))
    for role, bad in (("select", [100]), ("final", [4]), ("sensitivity", [0])):
        try:
            S.guard(role, bad)
        except ValueError:
            continue
        raise AssertionError(f"guard accepted {bad} for {role}")


def test_cells_and_arms():
    assert len(A.CELLS) == 15
    per = {}
    for c in A.CELLS:
        for m in A.METHODS:
            per[(A.family(c), m)] = sorted(a.name for a in A.ARMS if A.applicable(a, m, c))
    base = ["A0", "A1", "A2", "A3", "C1", "R"]
    for fam in ("vertex3", "vertex12", "sp", "knapsack"):
        assert per[(fam, "SPO")] == sorted(base + ["C2n", "C2l", "C3"])
        assert per[(fam, "DPO")] == sorted(base + ["A4", "A0s", "C2n", "C2l"])
        assert per[(fam, "DBB")] == sorted(base + ["C2n", "C2l"])
    assert per[("elec", "SPO")] == sorted(base + ["C3"])          # C2 on the X-vertex and benchmark cells only
    assert per[("elec", "DPO")] == sorted(base + ["A4", "A0s"])
    assert A.ARM["A0"].checkpoints == (64, 128) and A.ARM["R"].checkpoints == (64, 128)
    assert A.ARM["R"].dims == 5 and A.ARM["A3"].checkpoints == (64,)
    cfg = build()
    n_vb = 12 * (9 + 10 + 8)
    n_el = 3 * (7 + 8 + 6)
    assert cfg["counts"]["studies"] == (n_vb + n_el) * A.N_STUDIES, cfg["counts"]


def test_search_space():
    assert A.LR_RANGE == (1e-4, 1e-1) and A.PERT_RANGE == (1e-2, 1e2) and A.N_RANDOM_TRIALS == 15
    assert A.HALVING == (3, 10) and A.N_TRIALS == 64 and A.N_TRIALS_LONG == 128


def test_options():
    assert A.opts(A.ARM["A0"], True) == dict(tn=True, clip=False, fix="none", ref="", extra_sample=False)
    assert A.opts(A.ARM["A3"], False)["clip"] and A.opts(A.ARM["A3"], False)["fix"] == "normalize"
    assert A.opts(A.ARM["R"], False, True, False) == dict(tn=False, clip=True, fix="none", ref="", extra_sample=False)
    assert A.opts(A.ARM["A4"], False)["fix"] == "cv" and A.opts(A.ARM["A0s"], False)["extra_sample"]
    assert A.opts(A.ARM["C3"], False)["ref"] == "geom" and A.opts(A.ARM["C1"], False)["fix"] == "rescale"


def test_electricity():
    for L in (1, 10, 100):
        prob = PR.build(f"elec:L{L}")
        assert len(prob.blocks) == 3
        assert PR.brute_force_check(prob) < 1e-4, "solver disagrees with brute force"
        if L >= 10:
            sh = PR.leveraged_share(prob)
            assert min(sh.values()) > 0, f"no leveraged-lot optimum at L = {L}: {sh}"
        b = [blk.info for blk in prob.blocks]
        assert b[0]["test"][1] < b[1]["test"][1] < b[2]["test"][1]       # chronological, rolling


def test_vertex_solver():
    for cell in ("vertex3:c3", "vertex12:c2"):
        prob = PR.build(cell)
        blk = prob.blocks[0]
        V = torch.tensor(blk.Ctr)
        Aux = torch.tensor(blk.Atr)
        Y = prob.solve(V, Aux)
        best = (prob.enum(Aux) * V.unsqueeze(1)).sum(-1).max(1).values
        assert float(((Y * V).sum(1) - best).abs().max()) < 1e-4


def test_epfy_suite():
    assert len(A.EPFY_CELLS) == 15 and A.SUITES["main"] == tuple(A.CELLS)
    sts = A.studies("epfy")
    assert len(sts) == 15 * (7 + 8 + 6) * A.N_STUDIES, len(sts)       # the electricity cells' arms, C2 not run
    assert {s.arm for s in sts if s.method == "SPO"} == {"A0", "A1", "A2", "A3", "C1", "C3", "R"}
    for cell in ("epfy:BE_L100", "epfy:PJM_L10"):
        prob = PR.build(cell)
        assert len(prob.blocks) == 1 and prob.regret_mode == "aggregate"
        assert PR.brute_force_check(prob) < 1e-4, "solver disagrees with brute force"
        assert min(PR.leveraged_share(prob).values()) > 0


def test_extra_suites():
    assert len(A.studies("epfyw")) == 10 * A.N_STUDIES and {s.arm for s in A.studies("epfyw")} == {"A2w"}
    sts = A.studies("epfm")
    assert len(sts) == 10 * 3 * A.N_STUDIES and {s.method for s in sts} == {"DBB"}
    assert all(s.checkpoints == (A.N_TRIALS,) for s in sts)
    prob = PR.build("epfm:DE_L100")
    assert prob.blocks[0].Ctr.shape[1] == 15 and PR.brute_force_check(prob) < 1e-4


def test_epfyn_suite():
    sts = A.studies("epfyn")
    assert len(sts) == 2 * len(A.studies("epfy")) and len(A.EPFYN_CELLS) == 30
    for cell, m in (("epfy6:DE_L10", 7), ("epfy24:FR_L100", 25)):
        prob = PR.build(cell)
        assert prob.blocks[0].Ctr.shape[1] == m and PR.brute_force_check(prob) < 1e-4


def test_spx_suite():
    assert len(A.studies("spx")) == 3 * len(A.studies("epfy")) // 15
    prob = PR.build("spx:L100")
    assert prob.blocks[0].Ctr.shape == (2516, 13) and PR.brute_force_check(prob) < 1e-4
    assert 0.05 < PR.leveraged_share(prob)["all/train"] < 0.5


def test_ff12_suite():
    assert len(A.studies("ff12")) == len(A.studies("spx"))
    if not all(PR.ff_files_sha256().values()):
        print("skip ff12 data checks: FF_industry_returns/ has no data files")
        return
    for cell in ("ff12:L100", "ff12v:L100"):
        prob = PR.build(cell)
        assert prob.blocks[0].Ctr.shape[1] == 13 and PR.brute_force_check(prob) < 1e-4
        assert 0.05 < PR.leveraged_share(prob)["all/train"] < 0.5
    assert len(A.studies("ff12v")) == len(A.studies("ff12"))


def test_epfyk_suite():
    sts = A.studies("epfyk")
    assert {s.arm for s in sts} == {"A1k", "A3k", "Rk"} and len(sts) == 15 * 3 * 3 * A.N_STUDIES
    o = A.opts(A.ARM["Rk"], False, True, True, 0.5)
    assert o["clip"] and o["fix"] == "normalize" and o["kappa_rel"] == 0.5
    assert T._kappa(o, 200.0) == 100.0 and T._kappa(A.opts(A.ARM["A1"], False), 200.0) == A.KAPPA
    prob = PR.build("epfy:DE_L10")
    big = T.train_run(prob, prob.blocks[0], "SPO", A.opts(A.ARM["A1k"], False, kappa_rel=10.0), 0.01, 1.0, 0, epochs=2)
    none = T.train_run(prob, prob.blocks[0], "SPO", A.opts(A.ARM["A0"], False), 0.01, 1.0, 0, epochs=2)
    assert abs(big["test"] - none["test"]) < 1e-6          # radius 10 x mean norm: clipping never active here
    w = A.studies("epfykw")
    assert {s.arm for s in w} == {"A1kw", "A3kw", "Rkw"} and len(w) == len(sts)
    assert A.KAPPA_RANGE["Rkw"] == (0.001, 10.0) and A.KAPPA_RANGE["A1k"] == (0.1, 10.0)
    assert A.opts(A.ARM["Rkw"], False, True, False, 0.005)["clip"]


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name)
