"""Score two-second forecasts after an injury. All deaths are
scored across the ten currently active slots. Trade means a later
teammate kill on the opening killer within the two-second window.
The event margin is CT losses minus T losses. Equal-round scoring
averages losses within rounds, including simultaneous triggers.
"""

import numpy as np
import pandas as pd
from crocoiteaidnet16 import FILE, development, g, keys, m, sample, targets
from crocoitearcscore16 import plans
from crocoitearcview16 import prepare


def data(file=FILE):
    z = sample()
    with np.load(file) as f:
        for key in ("r", "t", "i", "j"):
            np.testing.assert_array_equal(z[key], f[key])
        bank = dict(f)
    d = development()[0]
    return d, z, bank


def groups(z):
    _, r, t, _, _, link, other, _, _, i, j, _, fresh, *_ = prepare()
    ids = keys(z["r"], z["tick"], z["i"], z["j"])
    goal = keys(r, t, i, j)
    a = np.argsort(ids)
    q = a[np.searchsorted(ids[a], goal)]
    assert len(np.unique(ids)) == len(ids)
    np.testing.assert_array_equal(ids[q], goal)
    out = plans(z, np.ones(len(ids), bool))
    for name, v in dict(contact=r >= 0, closed=fresh & ~link, clear=fresh & ~link & ~other, open=link).items():
        use = np.zeros(len(ids), bool)
        use[q[v]] = True
        out[name] = plans(z, use)["round"]
    return out


def base(z):
    live = z["live"]
    x = z["x"][:, 2]
    t = (z["t"] - z["start"]) / 6400
    q = np.arange(len(x))
    sign = (z["j"] < 5) * 2 - 1
    cols = [t, t**2, sign, z["dmg"] * sign / 100, x[q, z["j"], 5] * sign / 100, x[q, z["i"], 5] * sign / 100]
    for v in (live, live * x[:, :, 5] / 100, live * x[:, :, 7] / 4500):
        a, b = v[:, :5].sum(1), v[:, 5:].sum(1)
        cols.extend([a, b])
    a, b = live[:, :5].sum(1), live[:, 5:].sum(1)
    cols.extend([np.log(a / b), (a - b) / (a + b)])
    return np.column_stack(cols)


def truth(z):
    _, _, trade, _, _, _, dead = targets(z)
    t, c = dead[:, :5].sum(1), dead[:, 5:].sum(1)
    return dead, c - t, (t > 0) & (c > 0), trade


def price(x, win, margin, cv):
    y = win.astype(float)
    actual = np.zeros((len(y), 11))
    direct = np.zeros(len(y))
    for tr, te in zip(*cv, strict=True):
        base, st = m.transform(x, tr)
        test = st(x[te])
        direct[te] = m.expit(test @ m.logistic(base, y[tr], penalty=120))
        b = m.logistic(np.c_[base, 4 * margin[tr]], y[tr], penalty=120)
        actual[te] = m.expit((test @ b[:-1])[:, None] + 4 * np.arange(-5, 6) * b[-1])
    return actual, direct


def loss(z, p, events, win, cost):
    dead, delta, both, trade = events
    q = np.arange(len(dead))
    err = (p[:, :10] - dead) ** 2
    margin = p[:, 10:21]
    estimate = (margin * cost).sum(1)
    return np.c_[
        err.sum(1) / z["live"].sum(1),
        err[q, z["j"]],
        err[q, z["i"]],
        ((margin - np.eye(11)[5 + delta]) ** 2).sum(1),
        (p[:, 21] - both) ** 2,
        (p[:, 22] - trade) ** 2,
        (estimate - win) ** 2,
    ]


NAMES = ["slot", "injured", "shooter", "margin", "both", "trade", "win"]


def main():
    d, z, bank = data()
    events = truth(z)
    x = base(z)
    win = d.win.to_numpy()[z["r"]]
    units = groups(z)
    rows = []
    for split, cv in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        cost, direct = price(x, win, events[1], cv)
        pred = {name.removeprefix(split + "_"): p for name, p in bank.items() if name.startswith(split + "_")}
        err = {name: loss(z, p, events, win, cost) for name, p in pred.items()}
        for scope, (r, reduce) in units.items():
            meta = d.iloc[r].reset_index(drop=True)
            scores = {name: reduce(v) for name, v in err.items()}
            for name, v in scores.items():
                if name != "full":
                    g.summarize(rows, meta, "brier", split, scope, name + "_vs_full", NAMES, v, scores["full"])
            g.summarize(
                rows, meta, "brier", split, scope, "plain_vs_geometry", NAMES, scores["plain"], scores["geometry"]
            )
            g.summarize(
                rows,
                meta,
                "brier",
                split,
                scope,
                "direct_vs_full",
                ["win"],
                reduce(((direct - win) ** 2)[:, None]),
                scores["full"][:, [-1]],
            )
            if scope == "round":
                print(split, {k: v.mean(0)[[1, 3, 6]].round(5).tolist() for k, v in scores.items()})
    pd.DataFrame(rows).to_csv(m.OUT / "crocoiteaidscore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
