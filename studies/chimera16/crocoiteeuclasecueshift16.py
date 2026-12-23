"""Separate the variance of a cue update from its agreement with
held residuals. Use matched factorial edges and unchanged combat odds."""

import numpy as np
import pandas as pd
from crocoiteeuclasebalancescore16 import SIDE
from crocoiteeuclasecuescore16 import CLOCK, FILE, NET, OUT, SPLITS, bank, development, pack, sample, score, units
from scipy.special import expit


def split_loss(y, base, plus):
    change = plus - base
    innovation = 2 * change * (base - y)
    var = change**2
    diff = (plus - y) ** 2 - (base - y) ** 2
    np.testing.assert_allclose(diff, innovation + var, atol=1e-7)
    return np.c_[var, innovation, diff, 0.5 * innovation + 0.25 * var]


def main():
    rows = []
    z = sample()
    d = development()[0]
    with np.load(FILE) as a, np.load(CLOCK) as c, np.load(NET) as f:
        q = a["q"]
        plan = units(dict(r=z["r"][a["s"]]), q, dict(all=q >= 0, active=a["duels"] > 0, quiet=a["duels"] == 0))
        truth = a["actual"] @ SIDE
        for split in SPLITS:
            key = split + "_"
            pp = bank(f, c, key)
            p = {k: pack(a, v.mean(0)[:, 0]) @ SIDE for k, v in pp.items()}
            win = a["win"]
            odds = a[key + "combat"]
            order = ["none", "s", "f", "sf", "d", "sd", "fd", "sfd"]
            for bit, label in enumerate("sfd"):
                pairs = [(p[order[i]], p[order[i | (1 << bit)]]) for i in range(8) if not i & (1 << bit)]
                hp = np.mean([split_loss(truth, x, y) for x, y in pairs], axis=0)
                price = np.mean([split_loss(win, expit(odds - x), expit(odds - y)) for x, y in pairs], axis=0)
                costs = {label: np.c_[hp, price]}
                costs["zero"] = costs[label] * 0
                names = [k + "_" + part for k in ("hp", "price") for part in ("size", "alignment", "net", "half")]
                score(rows, d, plan, split, "edge", costs, names, "zero")
            variants = dict(
                all=np.mean([p[k] for k in order], axis=0),
                no_step=np.mean([p[k] for k in ("none", "s", "d", "sd")], axis=0),
                shot=(p["none"] + p["s"]) / 2,
                none=p["none"],
                simple=p["quiet"],
            )
            costs = {k: np.c_[(v - truth) ** 2, (expit(odds - v) - win) ** 2] for k, v in variants.items()}
            score(rows, d, plan, split, "blend", costs, ["swing", "win"], "none")
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasecueshift.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
