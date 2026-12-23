"""Ising joint forecasts vs the same network without interactions.
Break dependence after fitting by taking the product of marginals.
Joint Brier is the sum over 1,024 mutually exclusive patterns.
Score with and without fatal damage and at first impact only.
"""

import numpy as np
import pandas as pd
from crocoitebranchnet16 import BITS, FILE, summary
from crocoiteonsetcover16 import at, data, designs, g, m, plans
from crocoiteonsetprice16 import price, targets


def load():
    d, z, _ = data()
    with np.load(FILE) as f:
        for k in ("r", "t", "i", "j"):
            np.testing.assert_array_equal(z[k], f[k])
    dead = targets(z)[0][:, :, 3]
    code = dead.astype(np.int64) @ (1 << np.arange(10))
    return d, z, code


def product(p):
    out = np.ones((len(p), 1))
    for v in p.T:
        out = np.c_[out * (1 - v[:, None]), out * v[:, None]]
    return out


def slices(z):
    q = np.arange(len(z["r"]))
    hp = at(z, -1)[q, z["j"], 5]
    fatal = z["dmg"] >= hp
    units = plans(z, q >= 0)
    for k, h in dict(fatal=fatal, live=~fatal, even=z["live"][:, :5].sum(1) == z["live"][:, 5:].sum(1)).items():
        units[k] = plans(z, h)["round"]
    return units


def loss(z, p, code, win, cost):
    q = np.arange(len(code))
    tab = summary()
    obs = tab[code]
    stats = p @ tab
    err = (stats - obs) ** 2
    val = (stats[:, 10:21] * cost).sum(1)
    return np.c_[
        (p * p).sum(1) + 1 - 2 * p[q, code],
        -np.log(p[q, code].clip(1e-12)),
        err[:, 10:21].sum(1),
        err[:, :10].sum(1) / z["live"].sum(1),
        err[q, z["i"]],
        err[q, z["j"]],
        err[:, 21],
        err[:, 24],
        err[:, 25:].mean(1),
        (val - win) ** 2,
    ]


def main():
    d, z, code = load()
    win = d.win.to_numpy()[z["r"]].astype(float)
    delta = BITS[code, 5:].sum(1) - BITS[code, :5].sum(1)
    x = designs(d, z)["surviving"]
    units = slices(z)
    names = ["joint", "nll", "margin", "death", "shooter", "target", "both", "multi", "pair", "win"]
    rows = []
    with np.load(FILE) as f:
        for split, cv in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            cost, direct = price(x, win, delta, cv)
            err = {}
            for k in f.files:
                if not k.startswith(split + "_"):
                    continue
                p = f[k]
                err[k.removeprefix(split + "_")] = loss(z, p, code, win, cost)
                if k == split + "_joint":
                    err["product"] = loss(z, product((p @ BITS).clip(0, 1)), code, win, cost)
            for scope, (r, reduce) in units.items():
                meta = d.iloc[r].reset_index(drop=True)
                v = {k: reduce(a) for k, a in err.items()}
                for k, a in v.items():
                    if k != "joint":
                        g.summarize(rows, meta, "law", split, scope, k + "_vs_joint", names, a, v["joint"])
                g.summarize(
                    rows,
                    meta,
                    "law",
                    split,
                    scope,
                    "direct_vs_joint",
                    ["win"],
                    reduce(((direct - win) ** 2)[:, None]),
                    v["joint"][:, [-1]],
                )
                if scope == "round":
                    print(split, {k: a.mean(0).round(6).tolist() for k, a in v.items()})
    pd.DataFrame(rows).to_csv(m.OUT / "crocoitebranchscore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
