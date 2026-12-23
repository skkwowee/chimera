"""Price one active engagement per landmark, holding the selection constant."""

import numpy as np
import pandas as pd
from crocoiteeuclasegalefield16 import ROUTE
from crocoiteeuclasejadeeval16 import losses, m, score
from crocoiteeuclasejadescale16 import shift
from crocoiteeuclaselarchnet16 import DATA, OUT, SPLITS, load
from crocoiteeuclaselarchnet16 import FILE as NET
from crocoiteeuclaselarchrace16 import FILE as RACE
from crocoitefeedscore16 import units

GALE = OUT / "crocoiteeuclasegalecompare-local.npz"


def spread():
    with np.load(ROUTE) as f:
        lane = f["now"][:, :, :, 0]
    a, b = lane[:, :5], lane[:, 5:]
    t, c = a.sum(1), b.sum(1)
    return np.c_[(t - c).max(1), (a.max(1) - b.max(1)).max(1), (t * c).sum(1)]


def choose(a):
    x = a["base"]
    weight = x[:, 13] + 0.5 * x[:, 12] + 0.25 * x[:, 2]
    order = np.lexsort((a["p"], -weight, a["q"]))
    return order[np.unique(a["q"][order], return_index=True)[1]]


def prices(b, split, pre, observed, cases):
    y = b["win"]
    n = len(y)
    price = np.zeros((n, cases.shape[1]))
    for tr, te in zip(b[split + "_tr"], b[split + "_te"], strict=True):
        xx, st = m.transform(b["state"], tr)
        design = np.c_[xx, 4 * pre[tr]]
        beta = m.logistic(np.c_[design, 4 * observed[tr]], y[tr], penalty=120)
        j = design.shape[1]
        v = np.c_[st(b["state"][te]), 4 * pre[te]] @ beta[:j]
        price[te] = m.expit(v[:, None] + 4 * cases[te] @ beta[j:])
    return price


def main():
    b, z, d, plan = load()
    n = len(b["s"])
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    rows = []
    state = spread()
    with np.load(DATA) as a, np.load(NET) as net, np.load(RACE) as multi, np.load(GALE) as gale:
        pick = choose(a)
        q = a["q"][pick]
        print(len(q), len(np.unique(r[q])))
        groups = units(dict(r=ids), r, dict(all=r >= 0, active=np.isin(np.arange(n), q)))

        def pack(v):
            out = np.zeros((n, *v.shape[1:]))
            out[q] = v[pick]
            return out

        sign = np.where(a["p"] < 5, 1.0, -1.0)
        means = pack(np.c_[a["base"][:, 12:14], a["full"][:, 1], a["base"][:, 2]] * sign[:, None])
        for split in SPLITS:
            k = split + "_"
            direct = gale[k + "spread_direct"]
            anchor = gale[k + "spread_scaled"]
            vals = dict(direct=direct, anchor=anchor)
            tiny = np.empty((n, 1, 0))
            vals["static"] = prices(b, split, np.c_[state, means], tiny[:, 0], tiny)[:, 0]
            for key, y in dict(
                race=a["first"],
                cover=a["cover"][:, None],
                hurt=(a["incoming"] <= 128)[:, None],
                death=(a["down"] <= 128)[:, None],
            ).items():
                num = y.shape[1]
                obs = pack(y * sign[:, None])
                cases = pack(sign[:, None, None] * np.eye(num + 1)[:, 1:][None])
                price = prices(b, split, state, obs, cases)
                for variant in ("base", "full", "wrong", "move", "cue"):
                    p = multi[k + variant] if key == "race" else net[k + key + "_" + variant][:, None]
                    v = pack(p)
                    vals[key + "_" + variant] = price[:, 0] + (v * (price[:, 1:] - price[:, :1])).sum(1)
                vals[key + "_shift"] = shift(anchor, vals[key + "_full"], vals[key + "_base"], 1)
            costs = {key: losses(b["win"], p) for key, p in vals.items()}
            for ref in ("direct", "anchor", "race_full"):
                score(rows, d, groups, split, "price", costs, ["win", "log"], ref)
            print(split)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaselarchprice.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
