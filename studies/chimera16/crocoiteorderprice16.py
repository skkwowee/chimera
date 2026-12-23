"""Focal-side win with friendly and hostile shooter columns.
Swap resource blocks and keep relative margins in the focal frame.
Use actual events only on training folds.
"""

import numpy as np
import pandas as pd
from crocoiteordernet16 import FILE, order
from crocoiteorderscore16 import endpoints, plans
from crocoiteprice16 import coupling, ingredients, predict
from crocoitescore16 import LAW, development, g, labels, local, m, read


def orient(z, bank, x):
    i = bank["ix"]
    same = z["u"][i] // 5 == bank["player"] // 5
    actor = z["core"][i]
    np.testing.assert_array_equal(actor[:, 0], z["u"][i] < 5)
    core = np.c_[bank["player"] < 5, same, actor[:, 1:4] * same[:, None], actor[:, 1:4] * (~same[:, None])]
    us, them = actor[:, 4:7], actor[:, 7:10]
    return np.c_[core, np.where(same[:, None], us, them), np.where(same[:, None], them, us), x[:, 10:]]


def main():
    z, _, bank = read(FILE)
    b = local(z, bank)
    d = development()[0]
    units = plans(b, bank)
    _, _, a, h = labels(z, bank)
    target = order(a, h)
    signed, y, delta = ingredients(z, bank)
    x = orient(z, bank, signed)
    np.testing.assert_array_equal(y, d.win.to_numpy()[b["r"]] == (bank["player"] < 5))
    simple = endpoints(np.eye(10))[:, :2]
    timing = np.c_[simple, np.eye(10)[:, 5:]]
    rows = []
    with np.load(LAW) as f:
        for k in ("r", "t", "u"):
            np.testing.assert_array_equal(z[k], f[k])
        for split, cv in g.clocks(d, dict(r=np.array([], int)), b["r"]):
            joint = coupling(f, split, bank)
            mass = joint.sum(2, keepdims=True)
            p = bank[split + "_full"]
            actual = joint @ bank[split + "_conditional"]
            np.testing.assert_allclose(actual.sum(1), bank[split + "_survival"], atol=2e-6)
            arms = dict(
                link=actual,
                free=mass * p[:, None],
                direct=mass * bank[split + "_direct"][:, None],
                mix=(actual + mass * p[:, None]) / 2,
            )
            scores = predict(cv, x, y, delta, target, simple * 0, dict(count=actual))
            scores.update(predict(cv, x, y, delta, target, simple, dict(binary=actual)))
            scores.update(predict(cv, x, y, delta, target, timing, arms))
            scores.update(predict(cv, signed, y, delta, target, simple * 0, dict(signed=actual)))
            loss = {k: ((v - y) ** 2)[:, None] for k, v in scores.items()}
            print(split, {k: round(float(v.mean()), 7) for k, v in loss.items()})
            for scope, (r, reduce) in units.items():
                for name in loss:
                    if name != "count":
                        g.summarize(
                            rows,
                            d.iloc[r].reset_index(drop=True),
                            "brier",
                            split,
                            scope,
                            "count_vs_" + name,
                            ["win"],
                            reduce(loss["count"]),
                            reduce(loss[name]),
                        )
    pd.DataFrame(rows).to_csv(m.OUT / "crocoiteorderprice.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
