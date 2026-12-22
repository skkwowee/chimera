"""Linarite. Score trade and survival forecasts before the opening.
The primary population includes every miss. Two posthumous replies
count as trades without a subsequent new death. Restrict the conditional
survival check to living traders. Fit resource prices for five branches:
no trade or a reply on either side with or without subsequent death.
Compare a constant post-trade death rate trained within each fold.
"""

import numpy as np
import pandas as pd
from linaritenet16 import FILE, labels
from roselitetrade16 import development, g, m, read, scopes


def price(z, cv, trade, own, fall):
    core = np.c_[z["core"], z["margin"]]
    branch = np.where(trade, 1 + 2 * own.astype(int) + fall, 0)
    x = np.eye(5)[branch][:, 1:]
    rate = np.empty(len(own))
    price = np.empty((len(own), 5))
    for tr, te in zip(*cv, strict=True):
        a, st = m.transform(core, tr)
        b = m.logistic(np.c_[a, 4 * x[tr]], z["win"][tr].astype(float), penalty=120)
        rate[te] = fall[tr & trade].mean()
        price[te] = m.expit((st(core[te]) @ b[:-4])[:, None] + 4 * np.r_[0, b[-4:]])
    return rate, price


def components(p, ally):
    r, d = p[:, :10], p[:, 10:]
    q = r.sum(1)
    joint = np.column_stack([1 - q, *[(v * side).sum(1) for side in (~ally, ally) for v in (r - d, d)]])
    np.testing.assert_allclose(joint.sum(1), 1, atol=1e-6)
    return r, d, q, joint


def run(file, dest, names, comparisons):
    z, net, arms = read(file)
    a, b, trade, w, _, _, _, fall = labels(z)
    ally = np.arange(10) // 5 == z["u"][:, None] // 5
    who = np.arange(10) == w[:, None]
    own = w // 5 == z["u"] // 5
    y = np.eye(5)[np.where(trade, 1 + 2 * own.astype(int) + fall, 0)]
    d = development()[0]
    meta = d.iloc[z["r"]].reset_index(drop=True)
    rows = []
    for split, cv in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        rate, cost = price(z, cv, trade, own, fall)
        direct = net[split + "_real"]
        scores = {}
        for name in names:
            key = split + "_" + ("remaining" if name == "constant" else name)
            if key not in arms:
                continue
            v = arms[key].astype(float)
            if name == "constant":
                v[:, 10:] = v[:, :10] * rate[:, None]
            r, death, q, joint = components(v, ally)
            win = (joint * cost).sum(1)
            cond = (death * who).sum(1) / (r * who).sum(1).clip(min=1e-12)
            scores[name] = np.c_[
                (q - trade) ** 2,
                ((q - death.sum(1)) - (trade & ~fall)) ** 2,
                (death.sum(1) - fall) ** 2,
                ((joint - y) ** 2).sum(1),
                ((r - death - who * (trade & ~fall)[:, None]) ** 2).sum(1),
                (win - z["win"]) ** 2,
                ((win + direct) / 2 - z["win"]) ** 2,
                (cond - fall) ** 2,
            ]
        for scope, i in scopes(z).items():
            for one, two in comparisons:
                if one not in scores or two not in scores:
                    continue
                g.summarize(
                    rows,
                    meta.iloc[i],
                    "brier",
                    split,
                    scope,
                    one + "_vs_" + two,
                    ["trade", "survive", "fall", "joint", "named_survive", "win", "blend"],
                    scores[one][i, :7],
                    scores[two][i, :7],
                )
                j = i[b[i] > 0]
                g.summarize(
                    rows,
                    meta.iloc[j],
                    "conditional",
                    split,
                    scope,
                    one + "_vs_" + two,
                    ["fall"],
                    scores[one][j, 7:],
                    scores[two][j, 7:],
                )
        print(split, {k: v[b > 0, 7].mean().round(6) for k, v in scores.items()})
    pd.DataFrame(rows).to_csv(m.OUT / dest, index=False, float_format="%.10f")


if __name__ == "__main__":
    run(
        FILE,
        "linaritescore.csv",
        ("direct", "remaining", "wrong", "all", "only", "constant"),
        [(x, "remaining") for x in ("direct", "wrong", "all", "only", "constant")],
    )
