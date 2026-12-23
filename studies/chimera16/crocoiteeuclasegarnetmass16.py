"""Score branch dependence against its own product of marginals.
No conditioned outcome is passed to a held forecast."""

import numpy as np
import pandas as pd
from crocoiteeuclasegarnetchain16 import FILE as CHAIN
from crocoiteeuclasegarnetchain16 import MODES
from crocoiteeuclasegarnetscore16 import BOARD, OUT, SIDE, SPLITS, TEN, distribution, flank, load, losses, score


def branch(raw):
    raw = raw.astype(float)
    raw /= raw[:, :, 0].sum(1)[:, None, None]
    prob = raw[:, :, 0]
    cond = raw[:, :, 1:] / prob[:, :, None].clip(1e-30)
    marginal = raw[:, :, 1:].sum(1)
    assert cond.max() < 1 + 1e-6
    joint = (prob[:, :, None] * distribution(cond.reshape(-1, 10)).reshape(len(raw), 6, 11)).sum(1)
    np.testing.assert_allclose(joint @ np.arange(-5, 6), marginal @ SIDE, atol=1e-7)
    return prob, cond, marginal, joint


def main():
    rows = []
    b, z, d, plan = load()
    y = b["y"].any(2).astype(float)
    target = distribution(y)
    p = b["killer"]
    u = np.arange(len(p))
    actor = np.arange(10)
    other = b["alive"] & (p[:, None] != actor)
    enemy = other & (actor // 5 != p[:, None] // 5)
    ally = other & ~enemy
    pair = y * y[u, p, None]

    def errors(prob, mass, together, board):
        def err(mask):
            return (((pair - together) ** 2) * mask).sum(1)

        return np.c_[
            ((prob - y) ** 2).sum(1),
            ((prob - y) @ SIDE) ** 2,
            err(ally),
            err(enemy),
            ((mass - target) ** 2).sum(1),
            -np.log((target * mass).sum(1).clip(1e-12)),
            losses(b["win"], (mass * board).sum(1)),
        ]

    names = ["dead", "swing", "ally", "enemy", "pmf", "log", "win", "nll"]
    with np.load(CHAIN) as f, np.load(BOARD) as c, np.load(TEN) as a:
        for split in SPLITS:
            key = split + "_"
            board = c[key + "base_table"]
            costs = {}
            for k in MODES:
                prob, cond, margin, mass = branch(f[key + k])
                np.testing.assert_allclose(margin[u, p], 1 - prob[:, 0], atol=1e-7)
                costs[k] = errors(margin, mass, (prob[:, 1:, None] * cond[:, 1:]).sum(1), board)
                costs[k + "_product"] = errors(margin, distribution(margin), margin * margin[u, p, None], board)
            base = flank(b, a, key)
            costs["flank"] = errors(base, distribution(base), base * base[u, p, None], board)
            refs = dict(
                plain=["binary", "named", "rotate", "deep"],
                deep=["chain"],
                named=["rotate", "binary"],
                flank=["plain", "named", "chain"],
            )
            for ref, others in refs.items():
                score(rows, d, plan, split, "chain", {k: costs[k] for k in [ref, *others]}, names, ref)
            for k in ("binary", "named", "chain"):
                score(
                    rows,
                    d,
                    {"all": plan["all"]},
                    split,
                    "dependence",
                    {k: costs[k], k + "_product": costs[k + "_product"]},
                    names,
                    k + "_product",
                )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasegarnetmass.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
