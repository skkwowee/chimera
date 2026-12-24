"""Propagate settled turn forecasts into delayed openings and trade odds."""

import numpy as np
import pandas as pd
from crocoiteeuclaseaixjoint16 import main as forecast
from crocoiteeuclaseaixscore16 import OUT, compare, data, folds, read, weave
from crocoiteeuclasearlesbridge16 import empirical, losses
from crocoiteeuclasearlesfit16 import pairs, path
from crocoiteeuclasearleslink16 import scenarios, shares
from crocoiteeuclasearleswarp16 import correction, wane
from crocoiteeuclaselyonlink16 import bank
from crocoiteeuclaselyonprice16 import branch


def main():
    b, d, src, n, f = data()
    a = read("data", weave)
    net = forecast(export=True)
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

        def odds(x, p=p):
            raw = p * np.exp(np.clip(x, -2, 2))
            return raw * (pool(p) / pool(raw))[i]

        zero = np.zeros_like(p)
        shifts = dict(base=(zero, zero))
        for window in ("half", "full"):
            for model in ("move", "swap", "sound"):
                effect = net[k + window + model] - net[k + window + "state"]
                key = i * 10 + u
                support = np.bincount(key, effect[back])[key] - effect[back]
                if k == "strict_" and window == "full" and model == "move":
                    events = good & (i < size)
                    print(
                        "scheduled openings, changed support, returned, returned with changed support",
                        events.sum(),
                        sum(events & (abs(support) > 1e-8)),
                        sum(events & trade[i]),
                        sum(events & trade[i] & (abs(support) > 1e-8)),
                    )
                name = window + model
                shifts[name] = (effect, support)
                if model == "move":
                    shifts[window + "reverse"] = (-effect, -support)
                    shifts[window + "reply"] = (zero, support)
                    shifts[window + "open"] = (effect, zero)
        for tag, (shift, helping) in shifts.items():
            factor = np.exp(helping.clip(-2, 2))
            response = rate * factor / (1 - rate + rate * factor)
            late = odds(shift)
            np.testing.assert_allclose(pool(late), pool(p), atol=1e-7)
            allp = q + late
            dist = np.einsum("ij,ijk->ik", branch(a, q, late, response, size), t)
            if tag == "base":
                np.testing.assert_allclose(dist, bridge[k + "diagonal"], atol=1e-7)
            adjust = ((dist - bridge[k + "cant"]) * cost).sum(1)
            pred = apply(delta + adjust / 2)
            netloss = pool(sign * (allp * (1 - response) - (good & ~trade[i]))) ** 2
            vals[tag] = np.c_[
                (pool(allp - good) ** 2 + pool((allp - good) ** 2))[:size],
                netloss[:size],
                (pool(allp * response)[:size] - trade[:size]) ** 2,
                pool(good * (response - trade[i]) ** 2)[:size],
                ((dist - np.eye(9)[obs]) ** 2).sum(1),
                (pred - y) ** 2,
            ]
        plans = [(tag, "base") for tag in shifts if tag != "base"] + [
            ("fullmove", "fullswap"),
            ("fullmove", "fullreverse"),
            ("fullmove", "halfmove"),
        ]
        compare(
            rows,
            d,
            n["r"],
            y >= 0,
            0,
            "all",
            k[:-1],
            vals,
            plans,
            ["order", "unanswered", "return", "given", "counts", "win"],
        )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseaixrelay.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
