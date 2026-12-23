"""Reprice site access when current enemies have potential lines
toward the approach. Compare routes with current exposure, no smoke,
wrong partners, and mismatched site. Include nearest reinforcements
and observed C4 access for the richer plant and win comparisons.
"""

import numpy as np
import pandas as pd
from crocoiteaidscore16 import data, g, groups, m, plans, price, truth
from crocoitebuynet16 import FILE
from crocoitebuysite16 import approach, rotate, target
from crocoitebuystrata16 import slices
from crocoitec4carry16 import features
from crocoitec4help16 import arms
from crocoitec4path16 import FILE as PATH


def gate(d, z):
    with np.load(PATH) as f:
        for k in ("r", "t", "i", "j"):
            np.testing.assert_array_equal(z[k], f[k])
        valid, ray, raw, cone = (f[k] for k in ("valid", "ray", "raw", "cone"))
    live = z["live"]
    reach = approach(d, dict(x=z["x"][:, [2, 2]], r=z["r"], live=live))[:, :, :, 0]
    order = np.argsort(-reach[:, :5].sum(1), axis=1, kind="stable")
    peer = rotate(live)
    row = np.arange(len(live))[:, None]

    def score(cost):
        a = reach * cost
        v = np.take_along_axis(a, order[:, None], axis=2)
        return np.c_[v[:, :5].sum(1), v[:, 5:].sum(1)]

    def weight(v):
        return v.max(4).mean(3) * valid

    seen = weight(ray)
    focus = weight(ray * cone)
    current = z["clear"][:, 2].any(1)[:, :, None]
    return dict(
        view=score(seen),
        focus=score(focus),
        raw=score(weight(raw)),
        swap=score(seen[:, :, ::-1]),
        wrong=score(seen[row, peer]),
        current=score(current),
        early=score(ray[:, :, :, 0].any(3)),
        far=score(ray[:, :, :, 2].any(3)),
        new=score(seen * ~current),
        t=score(seen)[:, :2],
        ct=score(seen)[:, 2:],
        safe=score(valid * (1 - seen)),
        held=score((seen > 0) * valid),
    )


def prepare(d, z):
    v = gate(d, z)
    a = features(d, z)[0]
    window = arms(d, z)["window"][:, -2:]
    rich = np.c_[a["full"], window]
    return dict(
        clock=a["clock"],
        clockview=np.c_[a["clock"], v["view"]],
        window=np.c_[a["clock"], window],
        carrier=a["full"],
        rich=rich,
        **{key: np.c_[rich, col] for key, col in v.items()},
    )


def predict(x, delta, win, plant, cv, prob):
    cost, direct = price(x, win, delta, cv)
    h = np.zeros(len(x))
    for tr, te in zip(*cv, strict=True):
        train, st = m.transform(x, tr)
        h[te] = m.expit(st(x[te]) @ m.logistic(train, plant[tr], penalty=120))
    return np.c_[(cost * prob).sum(1), h, direct]


def main():
    d, z, bank = data(FILE)
    x = prepare(d, z)
    delta = truth(z)[1]
    win = d.win.to_numpy()[z["r"]].astype(float)
    plant = (target(z) <= 768).astype(float)
    label = np.c_[win, plant, win]
    units = groups(z)
    units["balanced"] = plans(z, slices(d, z)["balanced"])["round"]
    rows = []
    for split, cv in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        prob = bank[split + "_combined"][:, 10:21]
        p = {
            k: predict(a, delta, win, plant, cv, prob)
            for k, a in x.items()
            if split == "strict" or k in ("clock", "clockview", "rich", "view", "current", "wrong", "focus", "swap")
        }
        for scope, (r, reduce) in units.items():
            err = {k: reduce((v - label) ** 2) for k, v in p.items()}
            for k, v in err.items():
                if k != "view":
                    g.summarize(
                        rows,
                        d.iloc[r].reset_index(drop=True),
                        "gate",
                        split,
                        scope,
                        k + "_vs_view",
                        ["win", "plant", "direct"],
                        v,
                        err["view"],
                    )
            g.summarize(
                rows,
                d.iloc[r].reset_index(drop=True),
                "gate",
                split,
                scope,
                "clock_vs_clockview",
                ["win", "plant", "direct"],
                err["clock"],
                err["clockview"],
            )
            if scope == "round":
                print(split, {k: v.mean(0).round(6).tolist() for k, v in err.items()})
    pd.DataFrame(rows).to_csv(m.OUT / "crocoitec4gate.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
