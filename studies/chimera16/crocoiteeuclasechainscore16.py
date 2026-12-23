"""Evaluate source and occurrence separately, then score unconditional joint events."""

import numpy as np
import pandas as pd
from crocoitebondscore16 import score, units
from crocoiteeuclasechainnet16 import FILE, GRID, OUT, development, sample
from crocoiteeuclaseexitgrid16 import PAIR
from crocoiteeuclaseexitnet16 import FILE as NET
from crocoiteeuclaseexitreturn16 import FILE as OLD
from crocoiteeuclaseexitreturn16 import NAMES


def normalize(x):
    return x / x.sum(1, keepdims=True).clip(1e-30)


def integrate(x, v, rule="soft"):
    odds = np.exp(x.astype(float))
    if rule == "open":
        return odds / (1 + odds.sum(1, keepdims=True))
    if rule == "hard":
        v = np.eye(5)[v.argmax(1)]
    keep = 1 - np.eye(5)
    out = np.zeros_like(odds)
    for k in range(5):
        w = odds * keep[k, :, None]
        out += v[:, k, None, None] * w / (1 + w.sum(1, keepdims=True))
    return out


def forecasts(a, b, p, f, o, key):
    i, h = o["i"], o["h"]

    def pack(x):
        y = np.zeros((len(i0), 5, *x.shape[1:]))
        y[i, h] = x
        return y

    i0 = b["q"]
    pair = p[key + "full"]
    np.testing.assert_array_equal(p["v"], b["v"][i, h])
    risk = pack(pair[:, 6])
    v = normalize(risk)
    kill = f[key + "full"][:, 0]
    direct = integrate(a[key + "direct"], v, "open")
    alt = normalize(direct[:, :, 0])
    old = pack(o[key + "full"])
    old /= old.sum(1, keepdims=True).clip(1)
    x = a[key + "full"]
    banks = {k: integrate(a[key + k], v) for k in ("full", "wrong", "mute", "freeze", "solo", "stale", "open")}
    banks.update(
        hard=integrate(x, v, "hard"),
        unmasked=integrate(a[key + "open"], v, "open"),
        alternate=integrate(x, alt),
        old=old,
    )
    remaining = risk < risk.max(1, keepdims=True)
    candidate = pack(pair[:, [4, 4, 4, 7, 7]]) * remaining[:, :, None]
    banks["rank"] = normalize(candidate) * banks["full"].sum(1, keepdims=True)
    banks["blend"] = 0.5 * (banks["full"] + old)
    joint = {k: w * kill[:, None, None] for k, w in banks.items()}
    joint["direct"] = direct[:, :, 1:6]
    joint["self"] = banks["alternate"] * direct[:, :, 0].sum(1)[:, None, None]
    return banks, joint, dict(pair=v, alternate=alt)


def losses(p, y):
    mass = p.sum(1)
    t = y.sum(1)
    assert mass.max() < 1.00001
    return np.c_[
        (mass - t) ** 2,
        ((p - y) ** 2).sum(1) + (mass - t) ** 2,
        -np.log(np.where(t > 0, (p * y).sum(1), 1 - mass).clip(1e-10)),
    ]


def rank(p, y):
    v = normalize(p)
    top = p == p.max(1, keepdims=True)
    return np.c_[1 - (top * y).sum(1) / top.sum(1), ((v - y) ** 2).sum(1)]


def main():
    rows = []
    z = sample()
    d = development()[0]
    with np.load(FILE) as a, np.load(GRID) as b, np.load(PAIR) as p, np.load(NET) as f, np.load(OLD) as o:
        q = b["q"]
        meta = dict(r=z["r"][b["s"]])
        frag = a["v"].any(1)
        allplan = units(meta, q, dict(all=q >= 0))
        kills = units(meta, q, dict(killers=frag))
        for split in ("strict", "teams", "maps"):
            key = split + "_"
            banks, joint, v = forecasts(a, b, p, f, o, key)
            score(
                rows, d, kills, split, "victim", {k: rank(w, a["v"]) for k, w in v.items()}, ["error", "source"], "pair"
            )
            for j in (1, 4):
                y = a["y"][:, :, j]
                ret = units(meta, q, dict(returns=y.any(1)))
                name = NAMES[j]
                score(
                    rows,
                    d,
                    ret,
                    split,
                    name,
                    {k: rank(w[:, :, j], y) for k, w in joint.items()},
                    ["error", "source"],
                    "full",
                )
                for group, models in ((allplan, joint), (kills, banks)):
                    score(
                        rows,
                        d,
                        group,
                        split,
                        name,
                        {k: losses(w[:, :, j], y) for k, w in models.items()},
                        ["event", "brier", "nll"],
                        "full",
                    )
                if j == 4:
                    raw = f[key + "full"][:, 6]
                    score(
                        rows,
                        d,
                        allplan,
                        split,
                        name,
                        {
                            k: ((w - y.sum(1)) ** 2)[:, None]
                            for k, w in dict(full=joint["full"][:, :, j].sum(1), raw=raw).items()
                        },
                        ["event"],
                        "full",
                    )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasechainscore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
