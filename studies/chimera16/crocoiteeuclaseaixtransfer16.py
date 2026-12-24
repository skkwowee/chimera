"""Perturb delayed opening participants by predicted reorientation, preserving total timing mass."""

import numpy as np
import pandas as pd
from crocoiteeuclaseaixscore16 import OUT, compare, data, folds, read, store, weave
from crocoiteeuclasearlesbridge16 import empirical, losses
from crocoiteeuclasearlesfit16 import pairs, path
from crocoiteeuclasearleslink16 import scenarios, shares
from crocoiteeuclasearleswarp16 import correction, wane
from crocoiteeuclaselyonlink16 import bank
from crocoiteeuclaselyonprice16 import branch


def main():
    b, d, src, n, f = data()
    a = read("data", weave)
    l = read("label", store)
    net = read("net", store)
    pack = bank()
    z = shares()
    parts = correction()
    price = read("price", wane)
    y = read("price", path)["y"]
    bridge = read("bridge", path)
    size = len(src)
    count = f["live"].reshape(-1, 2, 5).sum(2)
    obs = losses(f, 128) @ np.array([3, 1])
    category = np.where(a["yes"], 1 + 4 * (a["dt"] > 32) + 2 * (a["victim"] >= 5) + (a["reply"] <= 128), 0)[:size]
    i, u, v = a["i"], a["u"], a["v"]
    e, rev, *_ = pairs(a)
    back = np.empty_like(i)
    back[e], back[rev] = rev, e
    good = (a["actor"][i] == u) & (a["victim"][i] == v)
    trade = a["reply"] <= 128
    sign = np.where(u < 5, 1.0, -1.0)

    def pool(x):
        return np.bincount(i, x)

    rows = []
    for k, tr, te in folds(b, src):
        t = empirical(tr, te, n["r"], count, obs, category)
        _, q, p, rate = next(row for row in scenarios(a, k, pack, z) if row[0] == "diagonal")
        delta, apply = parts(k)
        cost = price[k + "slack128"]
        vals = {}

        def fill(x):
            out = np.zeros(len(i))
            out[l["eligible"]] = x
            return out

        def odds(x, p=p):
            raw = p * np.exp(np.clip(x, -2, 2))
            return raw * (pool(p) / pool(raw))[i]

        x = fill(net[k + "full"][:, 0])
        control = fill(net[k + "peer"][:, 0])
        cue = fill(net[k + "zero"][:, 0])
        longer = fill(net[k + "full"][:, 1])
        change = x - control
        shifts = dict(
            base=0 * x,
            raw=x,
            enemy=x[back],
            either=x + x[back],
            peer=control,
            change=change,
            flip=-change,
            strong=3 * change,
            cues=3 * (x - cue),
            slow=longer,
            recipient=change[back],
        )
        for tag, shift in shifts.items():
            late = odds(shift)
            allp = q + late
            dist = np.einsum("ij,ijk->ik", branch(a, q, late, rate, size), t)
            if tag == "base":
                np.testing.assert_allclose(dist, bridge[k + "diagonal"], atol=1e-7)
            adjust = ((dist - bridge[k + "cant"]) * cost).sum(1)
            pred = apply(delta + adjust / 2)
            netloss = pool(sign * (allp * (1 - rate) - (good & ~trade[i]))) ** 2
            vals[tag] = np.c_[
                (pool(allp - good) ** 2 + pool((allp - good) ** 2))[:size],
                netloss[:size],
                ((dist - np.eye(9)[obs]) ** 2).sum(1),
                (pred - y) ** 2,
            ]
        plans = [(tag, "base") for tag in shifts if tag != "base"] + [("raw", "peer"), ("change", "flip")]
        compare(rows, d, n["r"], y >= 0, 0, "all", k[:-1], vals, plans, ["order", "unanswered", "counts", "win"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseaixtransfer.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
