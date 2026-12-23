"""Forecast winner from expected counts of surviving shifts and casualties.
Use observed movement only in training. A linear probability model
permits exact marginalization with no independence assumption."""

import numpy as np
import pandas as pd
from crocoitebondscore16 import OUT, score, units
from crocoitejasperprice16 import inputs
from crocoitemarbleface16 import BASE, FILE, GRID, ROUTE, development, g, rotate, sample
from crocoitemarbleprice16 import FILE as PRICE


def compose(a, b, f, probs, mode):
    q, w = a["q"], a["w"]
    ix = b["ix"]
    d = b["dist"][:, 3]
    access = np.exp(-d / 900) * b["live"][:, :, None]
    pressure = access[:, :5].sum(1) + (access * f["held"][ix, :, 0, None]).sum(1) * 2
    dest = pressure.argmax(1)
    sign = np.where(d.argmin(2) != dest[:, None], 1, -1)
    table = np.zeros((*sign.shape, 9))
    table[q, w] = probs
    if mode == "wrong":
        table = table[np.arange(len(d))[:, None], rotate(b["live"])]
    out = []
    for j in (0, 5):
        rows = table[:, j : j + 5]
        side = sign[:, j : j + 5]
        out.append(rows[:, :, 4].sum(1) * 8)
        if mode == "dead":
            continue
        out.extend([rows[:, :, 6].sum(1) * 4, rows[:, :, 7].sum(1) * 4])
        if mode == "combat":
            continue
        for k in (1, 2, 3):
            out.extend([2 * rows[:, :, k].sum(1), 2 * (rows[:, :, k] * side).sum(1)])
    if mode == "direct":
        out = []
    return np.column_stack(out) if out else np.zeros((len(d), 0))


def project(x, y, train, test, obs, pred):
    out = np.zeros(len(y))
    for tr, te in zip(train, test):
        mu = x[tr].mean(0)
        sd = x[tr].std(0).clip(0.025)
        state = ((x - mu) / sd).clip(-5, 5)
        A = np.c_[state[tr], obs[tr]]
        shift = A.mean(0)
        A -= shift
        avg = y[tr].mean()
        beta = np.linalg.solve(A.T @ A + np.eye(A.shape[1]) * 280, A.T @ (y[tr] - avg))
        out[te] = avg + (np.c_[state[te], pred[te]] - shift) @ beta
    return out.clip(0, 1)


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as a, np.load(GRID) as b, np.load(ROUTE) as f, np.load(BASE) as bank, np.load(PRICE) as price:
        s = a["s"]
        ix = b["ix"]
        for v in (f, price):
            np.testing.assert_array_equal(s, v["s"][ix])
        np.testing.assert_array_equal(a["y"], bank["y"])
        y = f["y"][ix, 4]
        u = inputs(z, f, "still")[ix]
        v = u[:, :28].reshape(len(s), 2, 14)
        x = np.c_[f["state"][ix], v.sum(1), abs(v[:, 0] - v[:, 1]), u[:, 28:]]
        groups = units(
            dict(r=z["r"][s]), np.arange(len(s)), dict(all=s >= 0, ctdown=z["p"][s] < 5, tdown=z["p"][s] >= 5)
        )
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            key = split + "_"
            costs = {}
            p = a[key + "face"].copy()
            p[:, 4:8] = a[key + "base"][:, 4:8]
            for mode in ("direct", "dead", "combat", "face", "wrong", "base", "line", "none"):
                obs = compose(a, b, f, a["y"], "face" if mode == "wrong" else mode)
                prob = bank[key + "none"] if mode == "none" else a[key + mode] if mode in ("base", "line") else p
                pred = compose(a, b, f, prob, mode)
                est = project(x, y, tr[:, s], te[:, s], obs, pred)
                costs[mode] = (est - y)[:, None] ** 2
            costs["path"] = (price[key + "base"][ix] - y)[:, None] ** 2
            score(rows, d, groups, split, "response", costs, ["win"], "face")
    pd.DataFrame(rows).to_csv(OUT / "crocoitemarblebridge.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
