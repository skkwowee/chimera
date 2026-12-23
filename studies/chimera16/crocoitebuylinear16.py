"""Challenge the learned objective representation with pooled access.
Order the sites by summed attacker reach. For each side summarize peak
and total pressure, count and HP near each site. Compare linear pricing
with identical forecast casualties, and a direct plant model. Rotating
access preserves the two positional summaries but breaks HP alignment.
"""

import numpy as np
import pandas as pd
from crocoiteaidarmor16 import designs
from crocoiteaidscore16 import data, g, groups, m, price, truth
from crocoitebuynet16 import FILE as ROSTER
from crocoitebuysite16 import FILE, approach, rotate, target


def models(d, z):
    x = designs(z)["armed"]
    hp = z["x"][:, 2, :, 5] / 100
    t = (z["t"] - z["start"]) / 6400
    live = z["live"]
    access = approach(d, dict(x=z["x"][:, [2, 2]], r=z["r"], live=live))
    peer = rotate(live)
    row = np.arange(len(x))[:, None]

    def summary(a):
        order = np.argsort(-a[:, :5].sum(1), axis=1, kind="stable")
        p = np.take_along_axis(a, order[:, None], axis=2)
        return np.column_stack(
            [
                v
                for side in (slice(0, 5), slice(5, 10))
                for v in (
                    p[:, side].max(1),
                    p[:, side].sum(1),
                    (p[:, side] * hp[:, side, None]).sum(1),
                    (p[:, side] > 0.6).sum(1),
                )
            ]
        )

    v = summary(access[:, :, :, 0])
    return dict(
        base=x,
        route=np.c_[x, v],
        clock=np.c_[x, v, v * t[:, None]],
        line=np.c_[x, summary(access[:, :, :, 1])],
        wrong=np.c_[x, summary(access[row, peer, :, 0])],
        peak=np.c_[x, v[:, [0, 1, 8, 9]]],
    )


def main():
    d, z, bank = data(FILE)
    win = d.win.to_numpy()[z["r"]].astype(float)
    plant = (target(z) <= 768).astype(float)
    delta = truth(z)[1]
    units = groups(z)
    arms = models(d, z)
    rows = []
    with np.load(ROSTER) as f:
        for k in ("r", "t", "i", "j"):
            np.testing.assert_array_equal(f[k], z[k])
        for split, cv in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            p = bank[split + "_route"]
            scores = {}
            for key, x in arms.items():
                cost, direct = price(x, win, delta, cv)
                val = (cost * f[split + "_combined"][:, 10:21]).sum(1)
                prob = np.zeros(len(x))
                for tr, te in zip(*cv, strict=True):
                    train, st = m.transform(x, tr)
                    prob[te] = m.expit(st(x[te]) @ m.logistic(train, plant[tr], penalty=120))
                scores[key] = np.c_[val, prob, direct, 0.5 * (val + p[:, 0])]
            scores["net"] = np.c_[p[:, 0], p[:, 1], bank[split + "_direct"][:, 0], p[:, 0]]
            y = np.c_[win, plant, win, win]
            for scope, (r, reduce) in units.items():
                err = {k: reduce((v - y) ** 2) for k, v in scores.items()}
                for k, v in err.items():
                    if k != "route":
                        g.summarize(
                            rows,
                            d.iloc[r].reset_index(drop=True),
                            "brier",
                            split,
                            scope,
                            k + "_vs_route",
                            ["margin_win", "plant", "direct_win", "blend_win"],
                            v,
                            err["route"],
                        )
                if scope == "round":
                    print(split, {k: v.mean(0).round(6).tolist() for k, v in err.items()})
    pd.DataFrame(rows).to_csv(m.OUT / "crocoitebuylinear.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
