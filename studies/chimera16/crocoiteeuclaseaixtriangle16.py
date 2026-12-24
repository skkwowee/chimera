"""Marginalize helper geometry over predicted opening identities."""

import numpy as np
import pandas as pd
from crocoiteeuclaseaixfit16 import fit, store
from crocoiteeuclaseaixscore16 import OUT, compare, data, folds, read, weave
from crocoiteeuclasearlesbridge16 import empirical, losses
from crocoiteeuclasearlesfit16 import path
from crocoiteeuclasearleslink16 import scenarios, shares
from crocoiteeuclasearleswarp16 import correction, wane
from crocoiteeuclaselyonlink16 import bank
from crocoiteeuclaselyonprice16 import branch


def forecasts(b, a, d, rows, controls=False):
    z = read("field", store)
    labels = read("sight", store)
    i, u, v = [a[k] for k in ("i", "u", "v")]
    lookup = np.full((len(a["r"]), 10, 10), -1)
    lookup[i, u, v] = np.arange(len(i))
    pair, helper = np.where((lookup[i, :, u] >= 0) & (np.arange(10) != v[:, None]))
    t = i[pair]
    shooter = u[pair]
    victim = v[pair]
    idx = lookup[t, helper, shooter]
    actual = np.flatnonzero((a["actor"][t] == shooter) & (a["victim"][t] == victim))
    actual = actual[np.argsort(idx[actual])]
    np.testing.assert_array_equal(idx[actual], labels["idx"])
    pos = a["x"][:, -1, :, 2:5]
    delta = pos[t, victim] - pos[t, helper]
    axis = pos[t, shooter] - pos[t, helper]

    def length(x):
        return np.linalg.norm(x, axis=1)

    gap = length(delta)
    cosine = (delta * axis).sum(1) / (gap * length(axis)).clip(1)
    base = np.c_[
        z["base"][idx, :5],
        a["wall0"][t, helper, shooter],
        a["smoke0"][t, helper, shooter],
        a["flash0"][t, helper].clip(0, 1),
    ]
    spacing = np.c_[np.log1p(gap), np.exp(-gap / 300), np.log1p(length(axis - delta))]
    angle = np.c_[cosine, cosine**2]
    x = dict(state=base, space=np.c_[base, spacing], angle=np.c_[base, angle], shape=np.c_[base, spacing, angle])
    if controls:
        x = dict(state=base, space=x["space"], helper=np.c_[base, spacing[:, :2]], duel=np.c_[base, spacing[:, 2]])
    j = t[actual]
    r = a["r"][j]
    targets = dict(trade=a["responder"][j] == helper[actual], sight=labels["visible"][:, 1:].any(1))
    result = {}
    for k, tr, te in folds(b, a["src"]):
        assert not tr[te[t], t].any()
        w = tr[:, j].astype("f") / np.bincount(r)[r].astype("f")
        for target, y in targets.items():
            if controls and target == "trade":
                continue
            vals = {}
            for tag, design in x.items():
                p = fit(design[actual], y, w, te[t], predict=design)
                vals[tag] = ((p[actual] - y) ** 2)[:, None]
                if k == "strict_":
                    test = j < a["size"]
                    print(target, tag, np.mean((p[actual[test]] - y[test]) ** 2))
                result[k + target + tag] = np.bincount(pair, p, minlength=len(i))
            compare(
                rows,
                d,
                r,
                j < a["size"],
                0,
                "given_pair",
                k[:-1],
                vals,
                [("space", "state"), ("helper", "state"), ("duel", "state"), ("space", "helper"), ("space", "duel")]
                if controls
                else [
                    ("shape", "state"),
                    ("shape", "space"),
                    ("shape", "angle"),
                    ("angle", "state"),
                    ("space", "state"),
                ],
                [target],
            )
    return result


def main(control=None):
    b, d, src, n, f = data()
    a = read("data", weave)
    rows = []
    net = forecasts(b, a, d, rows, control is not None)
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
    good = (a["actor"][i] == u) & (a["victim"][i] == v)
    trade = a["reply"] <= 128
    sign = np.where(u < 5, 1.0, -1.0)

    def pool(x):
        return np.bincount(i, x)

    for k, tr, te in folds(b, src):
        t = empirical(tr, te, n["r"], count, obs, category)
        _, q, p, rate = next(row for row in scenarios(a, k, pack, z) if row[0] == "diagonal")
        delta, apply = parts(k)
        cost = price[k + "slack128"]
        vals = {}

        if control is not None:
            models, plans = control(a, net, k, rate)
        else:
            models = dict(base=rate)
            for tag in ("state", "space", "angle", "shape"):
                direct = net[k + "trade" + tag].clip(0, 1)
                models[tag] = direct
                models["blend" + tag] = (direct + rate) / 2
                for target in ("trade", "sight"):
                    shift = net[k + target + tag] - net[k + target + "state"]
                    factor = np.exp(shift.clip(-2, 2))
                    models[target + tag] = rate * factor / (1 - rate + rate * factor)
            plans = [(tag, "base") for tag in models if tag not in ("base", "tradestate", "sightstate")] + [
                ("shape", "state"),
                ("shape", "space"),
                ("shape", "angle"),
                ("blendshape", "blendstate"),
                ("sightshape", "tradeshape"),
            ]
        for tag, response in models.items():
            late = p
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
    name = "triangle" if control is None else "offset"
    pd.DataFrame(rows).to_csv(OUT / ("crocoiteeuclaseaix" + name + ".csv"), index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
