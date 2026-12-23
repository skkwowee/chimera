"""Separate forecast of the next loss and a competing second event."""

import numpy as np
import pandas as pd
from crocoitebondrace16 import OUT, clocks, first, score
from crocoitefeedprice16 import context, integrate
from crocoiteforknet16 import FILE, development, g, sample


def decode(v, mode="full"):
    mass = v[:, :6]
    second = v[:, 6:18].reshape(-1, 2, 2, 3)
    if mode == "reverse":
        second = second[:, :, ::-1]
    if mode == "side":
        second = second[:, ::-1]
    if mode == "pool":
        second = second.mean(2, keepdims=True)
    joint = (mass[:, 1:5].reshape(-1, 2, 2, 1) * second).sum(2)
    pred = np.c_[mass[:, 0], joint[:, :, 0], joint[:, 0, 1:], joint[:, 1, 1:], mass[:, 5]]
    np.testing.assert_allclose(pred.sum(1), 1, atol=1e-5)
    return pred


def forecasts(f, split):
    out = {}
    for name in ("full", "static", "mute", "wrong", "reverse", "direct"):
        key = split + "_" + name
        if key not in f:
            continue
        a = f[key].astype(float)
        if name == "direct":
            out[name] = a[:, 18:26]
            continue
        out[name] = decode(a)
        if name == "full":
            out["flat"] = a[:, 18:26]
            out["mean"] = (out["flat"] + out["full"]) / 2
            for k in ("reverse", "side", "pool"):
                out["branch_" + k] = decode(a, k)
    return out


def evaluate(f, z, d):
    s, path = f["s"], f["path"]
    y = np.eye(8)[path]
    rows = []
    plan = clocks(z, s)
    _, pressure, sign = context(z, d, 0, s)
    win = d.win.to_numpy()[z["r"][s]].astype(float)
    step = np.array([0, 1, -1, 1, 1, -1, -1, 0])
    margin = np.array([0, 1, -1, 2, 0, 0, -2, 0])
    row = np.arange(len(s))[:, None]
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        pred = forecasts(f, split)
        loss = {}
        for name, v in pred.items():

            def summarise(a):
                return np.c_[
                    a[:, 3:7].sum(1),
                    a[:, 3] + a[:, 6],
                    a[:, 4] + a[:, 5],
                    a[:, 1] + a[:, 3] + a[:, 4],
                    a[:, 2] + a[:, 5] + a[:, 6],
                ]

            loss[name] = np.c_[
                ((v - y) ** 2).sum(1), -np.log((v * y).sum(1).clip(1e-9)), (summarise(v) - summarise(y)) ** 2
            ]
        score(rows, d, plan, split, "path", loss, ["sum", "log", "two", "same", "opposite", "own", "rival"], "full")
        cv = tr[:, s], te[:, s]
        direct, one = integrate(pressure, win, cv, (1 + sign * step[path]).astype(int), 3)
        _, two = integrate(pressure, win, cv, 5 + sign * margin[path], 11)
        firsttable = one[row, (1 + sign[:, None] * step).astype(int)]
        secondtable = two[row, (5 + sign[:, None] * margin).astype(int)]
        odds = {k: (v * secondtable).sum(1) for k, v in pred.items()}
        odds.update(plain=direct, first=(pred["full"] * firsttable).sum(1))
        score(rows, d, plan, split, "price", {k: ((v - win) ** 2)[:, None] for k, v in odds.items()}, ["win"], "full")
        v = pred["full"]
        for name, cols in (("same", [3, 6]), ("opposite", [4, 5]), ("either", [3, 4, 5, 6])):
            key = v[:, cols].sum(1)
            for cut in (0.05, 0.1, 0.15, 0.2, 0.3, 0.4):
                j = first(z["r"][s], z["t"][s], key >= cut, key)
                if not len(j):
                    continue
                hit = j[np.isin(path[j], cols)]
                rows.append(
                    dict(
                        panel="call",
                        scope="all",
                        split=split,
                        design=name,
                        cut=cut,
                        n=len(j),
                        forecast=key[j].mean(),
                        hits=len(hit),
                        quiet=(path[j] == 0).sum(),
                        lead=np.median(f["nxt"][hit]) if len(hit) else np.nan,
                    )
                )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    with np.load(FILE) as f:
        evaluate(dict(f), sample(), development()[0]).to_csv(
            OUT / "crocoiteforkscore.csv", index=False, float_format="%.10f"
        )
