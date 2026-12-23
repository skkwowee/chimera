"""Integrate future count states over both teams at the currently most
approached T site. Fit the outcome prices on allowed training rounds only."""

import numpy as np
import pandas as pd
from crocoiteeuclasejointdelta16 import adjust
from crocoiteeuclasejointlaw16 import DIST, FILE, TEAM
from crocoiteeuclasejointmix16 import FILE as MIX
from crocoiteeuclasejointnet16 import ROUTE, development, g, sample
from crocoitephenakitefit16 import m
from crocoitephenakitescore16 import OUT, PRICE, STATE, odds, score, units
from scipy.special import expit


def features(x, y):
    a, b = DIST[x].T
    c, d = DIST[y].T
    return np.column_stack([a, c, b, d, b > d, b < d, (b >= 2) & (d == 0), (d >= 2) & (b == 0), (b > 0) & (d > 0)])


def main():
    z = sample()
    d = development()[0]
    rows = []
    with (
        np.load(FILE) as a,
        np.load(ROUTE) as b,
        np.load(STATE) as f,
        np.load(PRICE) as pr,
        np.load(MIX) as mix,
        np.load(TEAM) as bank,
    ):
        s, q, j = a["s"], a["q"], a["j"]
        for h in (b, f, pr, mix, bank):
            np.testing.assert_array_equal(s, h["s"])
        site = b["route"][:, 2, :5, :, 0].sum(1).argmax(1)
        ix = np.arange(len(q))
        y = f["y"][q]
        state = f["state"][q, j]
        hp = f["hp"]
        delta = (hp[q, j] - hp[q, 0]) @ np.where(np.arange(10) < 5, 1.0, -1.0) / 100
        groups = units(dict(r=z["r"][s]), q, dict(all=q >= 0, first=j == 0, later=j > 0))
        truth = a["y"][ix, :, site]
        future = features(*truth.T)
        now = features(*a["strict_frozen"][ix, :, site].argmax(2).T)
        cells = features(*np.indices((21, 21)).reshape(2, -1))
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            key = split + "_"
            out = {k: np.zeros(len(q)) for k in ("base", "state", "point", "logit")}
            weights = np.zeros((len(q), 441))
            for train, test in zip(tr[:, s[q]], te[:, s[q]], strict=True):
                if not test.any():
                    continue
                for mode, x in (("base", state), ("state", np.c_[state, now])):
                    xx, tf = m.transform(x, train)
                    out[mode][test] = expit(tf(x[test]) @ m.logistic(xx, y[train], penalty=120))
                xx, tf = m.transform(np.c_[state, now], train)
                v, shift = m.transform(future - now, train)
                beta = m.logistic(np.c_[xx, v[:, 1:]], y[train], penalty=120)
                old = tf(np.c_[state[test], now[test]]) @ beta[: xx.shape[1]]
                slope = beta[xx.shape[1] :]
                change = (cells[None] - now[test, None]).reshape(-1, cells.shape[1])
                weights[test] = old[:, None] + (shift(change)[:, 1:] @ slope).reshape(test.sum(), -1)
            value = expit(weights)
            for mode in (
                "flip",
                "level",
                "average",
                "frozen",
                "survival",
                "walk",
                "still",
                "static",
                "wrong",
                "direct",
                "motion",
                "separate",
            ):
                p = (mix if mode in ("motion", "separate") else a)[key + mode][ix, :, site].astype(float)
                mass = (p[:, 0, :, None] * p[:, 1, None, :]).reshape(len(q), -1)
                np.testing.assert_allclose(mass.sum(1), 1, atol=1e-6)
                out[mode] = (value * mass).sum(1)
                if mode == "motion":
                    out["point"] = value[ix, mass.argmax(1)]
                    out["logit"] = expit((weights * mass).sum(1))
            out["combat"] = expit(odds(pr[key + "combat"])[q] + delta)
            p = bank[key + "full"][:, 9].reshape(-1, 2, 2)
            out["team"] = (p[:, 0].mean(1) + 1 - p[:, 1].mean(1)) / 2
            risk, low, high = adjust(split, site, value)
            out.update(
                exclusive=out["motion"] + low,
                negative=out["motion"] + 0.5 * low,
                strong=out["motion"] + 0.75 * low,
                positive=out["motion"] + 0.25 * high,
            )
            costs = {name: ((p - y) ** 2)[:, None] for name, p in out.items()}
            hot = units(dict(r=z["r"][s]), q, dict(hot=risk >= 0.4))
            score(
                rows,
                d,
                hot,
                split,
                "duel",
                {k: costs[k] for k in ("motion", "exclusive", "negative", "positive", "strong")},
                ["win"],
                "motion",
            )
            for ref in ("base", "motion"):
                score(rows, d, groups, split, ref, costs, ["win"], ref)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasejointprice.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
