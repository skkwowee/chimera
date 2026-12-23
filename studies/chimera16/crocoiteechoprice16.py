"""Does anticipation of a turn or a response shot improve win Brier?
Fit observed training responses conditional on the casualty margin,
then use expected responses only at inference. Plugging the mean into
a nonlinear link ignores dependence with casualties and uncertainty.
Control by swapping active teammates before scoring directional turns.
"""

import numpy as np
import pandas as pd
from crocoiteaidscore16 import data, g, groups, m, price, truth
from crocoitebuynet16 import FILE as ROSTER
from crocoitebuysite16 import rotate
from crocoitec4focus16 import models
from crocoiteechogeo16 import FILE
from crocoiteechonet16 import read, sound, targets


def action(z, h, v):
    sign = np.where(np.arange(10) < 5, 1.0, -1.0)
    live = z["live"]

    def gap(a):
        return (sign * live * a).sum(1)

    columns = [gap(v[:, :, 2]), gap(v[:, :, 0] + v[:, :, 1])]
    for j in range(2):
        direction = (h[:, :, j, 3] < 0).astype(int)
        toward = np.take_along_axis(v, direction[:, :, None], 2)[:, :, 0]
        weight = h[:, :, j, 0]
        columns.extend([gap(weight * toward), gap(weight * v[:, :, 2])])
    return np.column_stack(columns)


def main():
    d, z, bank = data(FILE)
    a = models(d, z)
    x = np.c_[a["clock"], a["both"][:, -8:]]
    y = d.win.to_numpy()[z["r"]].astype(float)
    delta = truth(z)[1]
    v = targets(z, d)[:, :, 0]
    h = sound(z, read(z), "full").reshape(len(y), 10, 2, 7)
    obs = action(z, h, v)
    peer = rotate(z["live"])
    row = np.arange(len(y))[:, None]
    units = groups(z)
    rows = []
    with np.load(ROSTER) as f:
        for key in ("r", "t", "i", "j"):
            np.testing.assert_array_equal(z[key], f[key])
        for split, cv in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            prob = f[split + "_combined"][:, 10:21]
            cost, _ = price(x, y, delta, cv)
            p = {k: action(z, h, bank[split + "_" + k][:, :, 0]) for k in ("none", "full", "older")}
            p["swap"] = action(z, h, bank[split + "_full"][row, peer, 0])
            scores = {"base": (cost * prob).sum(1)}
            for key, cols in (("all", [0, 1, 2, 3, 4, 5]), ("fire", [0]), ("turn", [1, 2, 4]), ("focus", [2, 3, 4, 5])):
                for tr, te in zip(*cv, strict=True):
                    train, st = m.transform(x, tr)
                    n = train.shape[1]
                    b = m.logistic(np.c_[train, 4 * delta[tr], 2 * obs[tr][:, cols]], y[tr], penalty=120)
                    logit = (st(x[te]) @ b[:n])[:, None] + 4 * np.arange(-5, 6) * b[n]
                    for name, vv in p.items():
                        adj = 2 * vv[te][:, cols] @ b[n + 1 :]
                        scores.setdefault(key + name, np.zeros(len(y)))[te] = (
                            m.expit(logit + adj[:, None]) * prob[te]
                        ).sum(1)
            for scope, (r, reduce) in units.items():
                err = {k: reduce(((s - y) ** 2)[:, None]) for k, s in scores.items()}
                for k, vv in err.items():
                    if k != "allfull":
                        g.summarize(
                            rows,
                            d.iloc[r].reset_index(drop=True),
                            "win",
                            split,
                            scope,
                            k + "_vs_allfull",
                            ["win"],
                            vv,
                            err["allfull"],
                        )
                if scope == "round":
                    print(split, {k: round(float(vv.mean()), 6) for k, vv in err.items()})
    pd.DataFrame(rows).to_csv(m.OUT / "crocoiteechoprice.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
