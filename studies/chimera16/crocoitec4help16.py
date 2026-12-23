"""Reinforcement timing on anonymous sites. The route estimate is
distance to a radar box divided by 225 world units per second. This
ignores doors, ladders, blocking, utility, movement plans and the C4.
Use an illustrative three-second gap for a lone T or exposed CT. A
missing nth arrival is coded at 24 seconds. Access summarizes both
sites, sorted by summed T reach at +32. Only live players at +32
enter the clocks, even in the impact-time control. Keep the combined
casualty margin forecast fixed throughout. Plant is direct at 12s.
"""

import numpy as np
import pandas as pd
from crocoiteaidscore16 import data, g, groups, m, plans, price, truth
from crocoitebuylinear16 import models
from crocoitebuynet16 import FILE
from crocoitebuysite16 import approach, target
from crocoitebuystrata16 import slices


def arrivals(d, z):
    live = z["live"]

    def reach(h):
        return approach(d, dict(x=z["x"][:, [h, h]], r=z["r"], live=live))

    current = reach(2)
    impact = reach(0)
    order = np.argsort(-current[:, :5, :, 0].sum(1), axis=1, kind="stable")

    def sort(a):
        return np.take_along_axis(a, order[:, None], axis=2)

    def get(a):
        ordered = sort(a)
        seconds = (-850 * np.log(ordered.clip(1e-6, 1)) / 225).clip(0, 24)
        return np.sort(seconds.reshape(-1, 2, 5, 2), axis=2)[:, :, :3]

    return get(current[:, :, :, 0]), get(impact[:, :, :, 0]), get(current[:, :, :, 1])


def arms(d, z):
    clock = models(d, z)["clock"]
    rt, prior, line = arrivals(d, z)
    t, c = rt[:, 0], rt[:, 1]

    def advantage(a, b):
        # Race between first arrival and the opponent's reinforcement.
        def lead(x):
            return np.tanh(x / 3)

        return np.c_[lead(b[:, 1] - a[:, 0]), lead(b[:, 0] - a[:, 1]), lead(b[:, 1] - a[:, 1]), lead(b[:, 2] - a[:, 2])]

    def gaps(a):
        return np.c_[np.tanh((a[:, 1] - a[:, 0]) / 3), np.tanh((a[:, 2] - a[:, 1]) / 3)]

    def window(a, b):
        # Signed local numbers after the first attacker has 3s to act.
        threshold = a[:, 0] + 3
        num = lambda x: m.expit((threshold[:, None] - x) * 2).sum(1)
        return num(a) - num(b)

    def add(v):
        return np.c_[clock, v]

    def race(a):
        return advantage(a[:, 0], a[:, 1])

    return dict(
        clock=clock,
        second=add(np.exp(-rt[:, :, 1].reshape(len(t), 4) / 4)),
        third=add(np.exp(-rt[:, :, 2].reshape(len(t), 4) / 4)),
        gap=add(np.c_[gaps(t), gaps(c)]),
        race=add(race(rt)),
        prior=add(race(prior)),
        line=add(race(line)),
        opposite=add(advantage(t, c[:, :, ::-1])),
        window=add(window(t, c)),
        reverse=add(window(c, t)),
        away=add(window(t, c[:, :, ::-1])),
    )


def main():
    d, z, f = data(FILE)
    x = arms(d, z)
    win = d.win.to_numpy()[z["r"]].astype(float)
    plant = (target(z) <= 768).astype(float)
    y = np.c_[win, plant]
    delta = truth(z)[1]
    units = groups(z)
    units["balanced"] = plans(z, slices(d, z)["balanced"])["round"]
    units["late"] = plans(z, z["t"] - z["start"] >= 75 * 64)["round"]
    units["supported"] = plans(z, z["live"].reshape(-1, 2, 5).sum(2).min(1) >= 3)["round"]
    rows = []
    for split, cv in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        values = {}
        p = f[split + "_combined"][:, 10:21]
        for key, features in x.items():
            cost, _ = price(features, win, delta, cv)
            prob = np.zeros(len(win))
            for tr, te in zip(*cv, strict=True):
                train, st = m.transform(features, tr)
                prob[te] = m.expit(st(features[te]) @ m.logistic(train, plant[tr], penalty=120))
            values[key] = np.c_[(cost * p).sum(1), prob]
        for scope in ("round", "first", "balanced", "late", "supported", "closed"):
            r, reduce = units[scope]
            err = {k: reduce((v - y) ** 2) for k, v in values.items()}
            meta = d.iloc[r].reset_index(drop=True)

            def compare(a, b, meta=meta, split=split, scope=scope, err=err):
                g.summarize(rows, meta, "brier", split, scope, a + "_vs_" + b, ["win", "plant"], err[a], err[b])

            for k in err:
                if k != "clock":
                    compare("clock", k)
            for k in ("opposite", "line", "prior"):
                compare(k, "race")
            compare("away", "window")
            if scope == "round":
                print(split, {k: v.mean(0).round(6).tolist() for k, v in err.items()})
    pd.DataFrame(rows).to_csv(m.OUT / "crocoitec4help.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
