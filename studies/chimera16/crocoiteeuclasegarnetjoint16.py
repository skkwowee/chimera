"""Separate changes in marginal accuracy from the joint distribution."""

import numpy as np
import pandas as pd
from crocoiteeuclasegarnetfield16 import FILE as FIELD
from crocoiteeuclasegarnetfield16 import MODES, I, J
from crocoiteeuclasegarnetmass16 import CHAIN, branch
from crocoiteeuclasegarnetparts16 import FILE as PARTS
from crocoiteeuclasegarnetparts16 import MODES as EXTRA
from crocoiteeuclasegarnetscore16 import BOARD, OUT, SIDE, SPLITS, TEN, distribution, flank, load, losses, score


def main():
    rows = []
    b, z, d, plan = load()
    y = b["y"].any(2).astype(float)
    target = distribution(y)
    pair = y[:, I] * y[:, J]
    same = I // 5 == J // 5

    def metrics(prob, joint, mass, table):
        np.testing.assert_allclose(mass.sum(1), 1, atol=2e-6)
        np.testing.assert_allclose(mass @ np.arange(-5, 6), prob @ SIDE, atol=3e-6)
        err = (joint - pair) ** 2
        return np.c_[
            ((prob - y) ** 2).sum(1),
            ((prob - y) @ SIDE) ** 2,
            err[:, same].sum(1),
            err[:, ~same].sum(1),
            ((mass - target) ** 2).sum(1),
            -np.log((target * mass).sum(1).clip(1e-12)),
            losses(b["win"], (mass * table).sum(1)),
        ]

    names = ["dead", "swing", "ally", "enemy", "pmf", "log", "win", "nll"]
    with np.load(PARTS) as e, np.load(FIELD) as f, np.load(BOARD) as c, np.load(TEN) as a, np.load(CHAIN) as h:
        for split in SPLITS:
            key = split + "_"
            table = c[key + "base_table"]
            costs = {}
            for k in (*MODES, *EXTRA):
                raw = (f if k in MODES else e)[key + k].astype(float)
                p = raw[:, :10]
                assert p[~b["alive"]].max() < 1e-10
                costs[k] = metrics(p, raw[:, 10:55], raw[:, 55:], table)
                if k == "field":
                    costs["product"] = metrics(p, p[:, I] * p[:, J], distribution(p), table)
            prob, cond, p, mass = branch(h[key + "chain"])
            joint = (prob[:, :, None] * cond[:, :, I] * cond[:, :, J]).sum(1)
            costs["chain"] = metrics(p, joint, mass, table)
            p = flank(b, a, key)
            costs["flank"] = metrics(p, p[:, I] * p[:, J], distribution(p), table)
            for ref in ("solo", "product", "chain", "flank", "sham", *EXTRA):
                score(rows, d, plan, split, "joint", {k: costs[k] for k in (ref, "field")}, names, ref)
            score(
                rows, d, {"all": plan["all"]}, split, "ablation", {k: costs[k] for k in ("solo", *EXTRA)}, names, "solo"
            )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasegarnetjoint.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
