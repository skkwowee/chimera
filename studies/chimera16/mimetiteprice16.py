"""Mimetite. Can a team actually reach the objective?
Price Adamite's predicted two-second casualty outcomes under the round
clock and each roster's reach to two anonymous radar regions. All
objective features use only current and earlier information. Condition
on observed casualties only during training. A direct logistic refit
uses the same inputs without the future count change.
"""

import numpy as np
import pandas as pd
from erythriteprice16 import changes, development, fit, g, groups, law, m, read, roster
from mimetitesite16 import FILE, REF


def load(z):
    with np.load(FILE) as f:
        for k in ("r", "t", "u"):
            np.testing.assert_array_equal(z[k], f[k])
        return dict(f)


def objective(z, w, linear=0, other=False):
    a, b = w["a"][:, :, :, linear], w["b"][:, :, :, linear]
    post = w["post"]
    order = np.argsort(-a[:, :5].sum(1), axis=1, kind="stable")
    if other:
        order = order[:, ::-1]

    def features(x, bomb):
        x = np.take_along_axis(x, order[:, None, :], 2)
        x[post, :, 0] = bomb[post]
        return x

    return features(a, w["bomb"]), features(b, w["nextbomb"])


def designs(z, w, core):
    seconds = w["seconds"]
    late = ((seconds - 70) / 40).clip(0, 1)
    sign = np.where(z["u"] < 5, 1.0, -1.0)
    post = w["post"]
    clock = np.c_[core, sign * seconds / 100, sign * late, sign * late**3, sign * post, sign * w["timer"] / 10]
    out = dict(core=core, clock=clock)
    for name, line, other in [("route", 0, False), ("linear", 1, False), ("other", 0, True)]:
        a, b = objective(z, w, line, other)

        def summary(x):
            t, c = x[:, :5], x[:, 5:]
            return np.column_stack([t.max(1), c.max(1), t.sum(1), c.sum(1)]) * sign[:, None]

        h = summary(a)
        f = h[:, ::2]
        out[name] = np.c_[clock, f, f * late[:, None]]
        if name == "route":
            out["wide"] = np.c_[clock, h, h * late[:, None]]
            out["move"] = np.c_[out["wide"], summary(b) - h]
    return out


def price(z, cv, core, us, them, a, b):
    i, j = np.indices((6, 6)).reshape(2, -1)
    obs = changes(us, them, a, b)
    hypo = changes(us[:, None], them[:, None], i, j)
    return fit(z, cv, core, obs, hypo, [0])


def direct(z, cv, x):
    p = np.zeros(len(x))
    for tr, te in zip(*cv, strict=True):
        train, st = m.transform(x, tr)
        coef = m.logistic(train, z["win"][tr].astype(float), penalty=120)
        p[te] = m.expit(st(x[te]) @ coef)
    return p


def masks(z, w, us, them):
    keep = groups(z, us, them)
    keep.update(
        late=np.flatnonzero((w["seconds"] >= 85) & ~w["post"]),
        early=np.flatnonzero(w["seconds"] < 60),
        pre=np.flatnonzero(~w["post"]),
    )
    return keep


def main():
    z, net, arms = read(REF)
    w = load(z)
    d = development()[0]
    meta = d.iloc[z["r"]].reset_index(drop=True)
    core, us, them, a, b = roster(z)
    xs = designs(z, w, core)
    rows = []
    for split, cv in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        mass = law(arms[split + "_full"], z)
        pred = {name: (mass * price(z, cv, x, us, them, a, b)).sum(1) for name, x in xs.items()}
        pred.update(direct=direct(z, cv, xs["wide"]), neural=net[split + "_real"])
        losses = {k: ((p - z["win"]) ** 2)[:, None] for k, p in pred.items()}
        print(split, {k: round(v.mean(), 7) for k, v in losses.items()}, flush=True)
        for scope, i in masks(z, w, us, them).items():
            for first, second in [
                ("core", "clock"),
                ("clock", "route"),
                ("core", "wide"),
                ("clock", "wide"),
                ("route", "wide"),
                ("linear", "route"),
                ("other", "route"),
                ("wide", "move"),
                ("direct", "wide"),
                ("neural", "wide"),
            ]:
                g.summarize(
                    rows,
                    meta.iloc[i],
                    "brier",
                    split,
                    scope,
                    first + "_vs_" + second,
                    ["win"],
                    losses[first][i],
                    losses[second][i],
                )
    pd.DataFrame(rows).to_csv(m.OUT / "mimetiteprice.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
