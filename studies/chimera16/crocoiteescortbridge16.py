"""At unresolved releases, marginalize a predicted five-second recovery
over plant and win odds. Include matched direct and prior path controls."""

import numpy as np
import omphacitecue16 as m
import pandas as pd
from crocoiteescortfetch16 import ROUTE
from crocoiteescortparts16 import BASE, FILE, OUT, mass, score, units
from crocoitepursejoint16 import FILE as PREV
from crocoitepursesite16 import build, g, objective


def main():
    z, d, a, x, _ = build()
    _, make = objective(z, d, a)
    rows = []
    with np.load(FILE) as f, np.load(BASE) as b, np.load(PREV) as prev, np.load(ROUTE) as geo:
        q, u = b["q"], b["u"]
        np.testing.assert_array_equal(a["s"][q], u)
        np.testing.assert_array_equal(geo["u"], u)
        ids, r = np.unique(z["r"][u], return_inverse=True)
        plan = units(dict(r=ids), r, dict(all=q >= 0, many=b["many"], instant=b["age"] == 0, old=b["age"] > 64))
        y = np.c_[prev["plant"][q], a["win"][q]]
        route = geo["route"][:, 4]
        near = np.exp(-route / 650) * a["live"][q]
        closing = (geo["direct"][:, 1] - geo["direct"][:, 4]) * near
        state = np.c_[x["both"], make("full")][q]
        rich = np.c_[
            state,
            near[:, :5].max(1),
            near[:, :5].sum(1),
            near[:, 5:].max(1),
            closing[:, :5].max(1),
            closing[:, :5].sum(1),
            closing[:, 5:].sum(1),
        ]
        picked = (f["y"] != 5).astype(float)
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            key = split + "_"
            chance = {k: 1 - f[key + k][:, 5] for k in ("nav", "move", "full")}
            chance["prior"] = 1 - mass(b[key + "move"][:, 2], b["r"], b["w"], len(u))[:, 5]
            pred = {k: np.zeros_like(y) for k in ["direct", "static", *chance]}
            pred["path"] = np.c_[prev[key + "fullplant"][q], prev[key + "fullpath"][q]]
            pred["pooled"] = np.c_[prev[key + "fullpre"][q], prev[key + "fulldirect"][q]]
            for train, test in zip(tr[:, u], te[:, u], strict=True):
                xx, transform = m.transform(rich, train)
                xt = transform(rich[test])
                zz, st = m.transform(state, train)
                for j in range(2):
                    outcome = y[train, j]
                    pred["static"][test, j] = m.expit(st(state[test]) @ m.logistic(zz, outcome, penalty=120))
                    pred["direct"][test, j] = m.expit(xt @ m.logistic(xx, outcome, penalty=120))
                    beta = m.logistic(np.c_[xx, 4 * picked[train]], outcome, penalty=120)
                    base = xt @ beta[:-1]
                    for k, p in chance.items():
                        pred[k][test, j] = (1 - p[test]) * m.expit(base) + p[test] * m.expit(base + 4 * beta[-1])
            score(rows, d, plan, split, "bridge", {k: (p - y) ** 2 for k, p in pred.items()}, ["plant", "win"], "move")
    pd.DataFrame(rows).to_csv(OUT / "crocoiteescortbridge.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
