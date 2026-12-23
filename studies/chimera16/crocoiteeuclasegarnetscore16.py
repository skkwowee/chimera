"""Compare matched winner-only, intermediate and joint objectives."""

import numpy as np
import pandas as pd
from crocoiteeuclaseflankmargin16 import DATA as FLANK
from crocoiteeuclaseflankmargin16 import (
    OUT,
    TEN,
    development,
    distribution,
    losses,
    plans,
    sample,
    score,
)
from crocoiteeuclasegarnetboard16 import FILE as BOARD
from crocoiteeuclasegarnetnet16 import DATA, MODES, SIDE, SPLITS
from crocoiteeuclasegarnetnet16 import FILE as NET
from scipy.special import expit


def load():
    with np.load(DATA) as a:
        b = dict(a)
    z = sample()
    d = development()[0]
    with np.load(FLANK) as a:
        plan, _ = plans(z, a)
    return b, z, d, plan


def cost(y, p, target):
    return np.c_[((p - y) ** 2).sum(1), ((p - y) @ SIDE) ** 2, ((distribution(p) - target) ** 2).sum(1)]


def flank(b, f, key, k="cue"):
    a = np.zeros_like(b["alive"], dtype=float)
    a[b["q"], b["p"]] = f[key + k]
    return a


def price(p, table):
    return (distribution(p) * table).sum(1)


def main():
    rows = []
    b, z, d, plan = load()
    y = b["y"].any(2).astype(float)
    target = distribution(y)
    allplan = {"all": plan["all"]}
    with np.load(NET) as f, np.load(BOARD) as c, np.load(TEN) as a:
        for split in SPLITS:
            key = split + "_"
            pp = {k: f[key + k].mean(0).astype(float) for k in MODES}
            pp["flank"] = flank(b, a, key)
            delta = (b[key + "offset"] * b[key + "te"]).sum(0)
            direct = {k: expit(delta + p @ SIDE) for k, p in pp.items()}
            direct.update({k: c[key + k] for k in ("base", "pair")})
            risks = {k: cost(y, p, target) for k, p in pp.items() if k not in ("direct", "mlp")}
            score(rows, d, plan, split, "actor", risks, ["dead", "swing", "pmf"], "flank")
            for panel in ("fixed", "base", "pair"):
                preds = direct.copy()
                if panel != "fixed":
                    for k in risks:
                        preds[k] = price(pp[k], c[key + panel + "_table"])
                costs = {k: losses(b["win"], p) for k, p in preds.items()}
                for ref in ("base", "pair", "direct", "mlp", "flank"):
                    score(rows, d, plan if ref == "base" else allplan, split, panel, costs, ["win", "nll"], ref)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasegarnetscore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
