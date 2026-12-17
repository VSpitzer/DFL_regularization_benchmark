"""Seed ranges of the protocol (section 2). Single source of truth: the runner imports from here and calls guard()
before training, so that selection seeds are never reused for the reported numbers.

    select       0-9      validation regret inside every TPE trial (successive halving: seeds 0-2 first, the better
                          half of the trials completed on 3-9)
    final        100-109  fresh seeds on which the configuration chosen by each study is re-trained (the same for
                          every arm, so comparisons are paired); 3 studies x 10 = 30 runs per arm and cell
    sensitivity  200-204  perturbation-scale curves
    DIAG_SUBSET_SEED      draws the fixed set of (at most) 256 training samples used by the diagnostics
"""
SELECT_SEEDS = tuple(range(0, 10))
FINAL_SEEDS = tuple(range(100, 110))
SENS_SEEDS = tuple(range(200, 205))
DIAG_SUBSET_SEED = 300

ROLES = {"select": SELECT_SEEDS, "final": FINAL_SEEDS, "sensitivity": SENS_SEEDS}


def _check_disjoint():
    names = list(ROLES)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            both = set(ROLES[a]) & set(ROLES[b])
            if both:
                raise AssertionError(f"seed roles {a} and {b} overlap: {sorted(both)}")


_check_disjoint()


def guard(role, seeds):
    """Raise unless every seed belongs to the range of `role`; returns the seeds as a tuple."""
    if role not in ROLES:
        raise ValueError(f"unknown seed role {role!r}; expected one of {sorted(ROLES)}")
    seeds = tuple(seeds)
    bad = [s for s in seeds if s not in ROLES[role]]
    if bad:
        raise ValueError(f"seeds {bad} are not in the {role} range {ROLES[role][0]}-{ROLES[role][-1]}")
    return seeds
