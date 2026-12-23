"""Mixture over killer survival with unchanged player death probabilities."""

import numpy as np
import pandas as pd
from crocoitebondnet16 import FILE
from crocoitebondsmooth16 import odds
from crocoitecostnet16 import rotate
from crocoitefeedvalue16 import (
    OUT,
    TEN,
    context,
    development,
    distribution,
    first,
    g,
    integrate,
    pack,
    sample,
    score,
    units,
)


def couple(base, risk, delta):
    t = risk[:, None]
    pos = np.minimum(base / t.clip(1e-12), (1 - base) / (1 - t).clip(1e-12))
    neg = np.minimum((1 - base) / t.clip(1e-12), base / (1 - t).clip(1e-12))
    delta = np.clip(delta, -neg, pos)
    a = base - t * delta
    b = base + (1 - t) * delta
    np.testing.assert_allclose((1 - t) * a + t * b, base, atol=1e-9)
    return a.clip(0, 1), b.clip(0, 1), risk


def clocks(z, s):
    ids, r = np.unique(z["r"][s], return_inverse=True)
    init = np.zeros(len(s), bool)
    init[first(r, z["t"][s], s >= 0, s * 0)] = True
    opening = (z["x"][s, 3, :, 5] > 0).sum(1) == 10
    return units(dict(r=ids), r, dict(all=s >= 0, first=init, opening=init & opening))


def joint(low, high, weight, dead, live, k):
    margin = (1 - weight[:, None]) * distribution(low) + weight[:, None] * distribution(high)

    def prob(p):
        return np.where(dead, p, 1 - p).prod(1)

    likelihood = (1 - weight) * prob(low) + weight * prob(high)
    pair = (1 - weight[:, None]) * low * low[k][:, None] + weight[:, None] * high * high[k][:, None]
    mask = live.copy()
    mask[k] = False
    actual = dead * dead[k][:, None]
    loss = (((pair - actual) ** 2) * mask).sum(1) / mask.sum(1)
    return margin, likelihood, loss


def run(z, d, f, b):
    rows = []
    n = len(z["r"])
    for key in ("p", "live", "q", "w", "y"):
        np.testing.assert_array_equal(f[key], b[key])
    s = np.unique(f["q"])
    p = z["p"][s]
    r = np.arange(len(s))
    k = r, p
    live = f["live"][s]
    others = live.copy()
    others[k] = False
    perm = rotate(others)
    _, pressure, _ = context(z, d, 0, s)
    win = d.win.to_numpy()[z["r"][s]].astype(float)
    dead = pack(f, f["y"][:, 0], n)[s]
    truth = dead @ np.where(np.arange(10) < 5, -1, 1) + 5
    onehot = np.eye(11)[truth.astype(int)]
    plan = clocks(z, s)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        _, table = integrate(pressure, win, (tr[:, s], te[:, s]), truth, 11)
        base = pack(f, f[split + "_full"][:, 0], n)[s]
        risk = base[k]
        quick = pack(f, f[split + "_full"][:, 1], n)[s][k].clip(0, risk)
        models = dict(independent=(base, base, risk))
        for mode in ("full", "static", "mute", "plain", "early", "direct"):
            key = split + "_" + mode
            if key not in b:
                continue
            v = b[key][:, :, 0].astype(float)
            delta = pack(f, v[:, 1] - v[:, 0], n)[s]
            branch = quick if mode == "early" else risk
            delta[k] = (1 - risk) / (1 - branch).clip(1e-12)
            models[mode] = couple(base, branch, delta)
            if mode == "full":
                for name, factor in (("odds", 1.0), ("gentle", 0.5), ("strong", 1.5)):
                    models[name] = odds(base, risk, pack(f, v[:, 0], n)[s], pack(f, v[:, 1], n)[s], k, factor)
                models["wrong"] = couple(base, risk, delta[r[:, None], perm])
                models["flip"] = couple(base, risk, np.where(others, -delta, delta))
                models["half"] = couple(base, risk, np.where(others, delta * 0.5, delta))
                delta[k] = 0
                models["detach"] = couple(base, risk, delta)
        loss = {}
        for mode, (lo, hi, t) in models.items():
            np.testing.assert_allclose((1 - t[:, None]) * lo + t[:, None] * hi, base, atol=1e-8)
            margin, likelihood, pair = joint(lo, hi, t, dead, live, k)
            pred = (table * margin).sum(1)
            loss[mode] = np.c_[((margin - onehot) ** 2).sum(1), -np.log(likelihood.clip(1e-9)), pair, (pred - win) ** 2]
        score(rows, d, plan, split, "board", loss, ["margin", "log", "pair", "win"], "full")
    return pd.DataFrame(rows)


def main():
    with np.load(TEN) as f, np.load(FILE) as b:
        run(sample(), development()[0], f, b).to_csv(OUT / "crocoitebondscore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
