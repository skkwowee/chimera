"""Does the identity pattern change the value of a two-kill sequence?
Separate returns and repeats from other losses with the same side counts."""

import numpy as np
import pandas as pd
from crocoitepinchvalue16 import m
from crocoitepursesite16 import build, g, objective
from crocoitezirconscore16 import (
    FIELD,
    FILE,
    NET,
    OUT,
    PEEK,
    TABLE,
    decode,
    edges,
    forecast,
    price,
    project,
    score,
    units,
)


def classes(v, feed):
    path = project(v, feed)["path"]
    _, w = edges()
    mass = v[:, 52:].reshape(-1, 50, 6)
    own = w[None, :] // 5 == feed[:, None] // 5
    repeat = mass[:, :, 4]
    trade = mass[:, :, 1:3].sum(2)
    extra = np.c_[(repeat * own).sum(1), (trade * own).sum(1), (trade * ~own).sum(1), (repeat * ~own).sum(1)]
    path[:, 3:7] -= extra
    assert path.min() > -1e-7
    return np.c_[path, extra].clip(0)


def main():
    z, d, a, x, _ = build()
    _, make = objective(z, d, a)
    rows = []
    with (
        np.load(FILE) as f,
        np.load(FIELD) as field,
        np.load(NET) as net,
        np.load(PEEK) as peek,
        np.load(TABLE) as bank,
    ):
        s = f["s"]
        ix = np.searchsorted(a["s"], s)
        np.testing.assert_array_equal(s, a["s"][ix])
        np.testing.assert_array_equal(s, bank["s"][ix])
        state = np.c_[x["both"][ix], make("full")[ix]]
        y = a["win"][ix]
        path = f["path"]
        obs = np.where(np.isin(f["branch"], [1, 2, 4]), path + 5, path)
        assert np.all(obs < 12)
        keypath = np.r_[np.arange(8), 3, 4, 5, 6]
        illegal = bank["illegal"][ix][:, keypath]
        t, c = a["t"][ix][:, keypath], a["c"][ix][:, keypath]
        gap = np.log((t.clip(0) + 0.5) / (c.clip(0) + 0.5))
        margin = a["margin"][ix][:, keypath]
        delta = np.stack(
            [
                4 * margin,
                4 * (gap - gap[:, :1]),
                (margin == 0) * 2.0,
                np.broadcast_to(2.0 * np.isin(keypath, [3, 4, 5, 6]), t.shape),
            ],
            2,
        )
        first = np.where(f["feed"] < 5, -1.0, 1.0)[:, None] * np.array([0, 1, -1, 1, 1, -1, -1, 0, 1, 1, -1, -1])
        rep = np.isin(np.arange(12), [8, 11])
        ret = np.isin(np.arange(12), [9, 10])
        detail = np.stack([first * rep, first * ret, np.broadcast_to(rep, t.shape), np.broadcast_to(ret, t.shape)], 2)
        ids, r = np.unique(z["r"][s], return_inverse=True)
        plan = units(dict(r=ids), r, dict(all=s >= 0, clear=z["view"][s, 7].any((1, 2)), first=a["init"][ix]))
        index = np.arange(len(s))
        assert not illegal[index, obs].any()
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            v, i, e, mass, group, makeq = forecast(z, f, field, net, peek, split)
            val = decode(v, i, e, mass, group, makeq("full"))[2]
            prob = classes(val, f["feed"])
            odds = dict(
                beryl=price(bank[split][ix], project(v, f["feed"])["path"], bank["illegal"][ix]),
                fixed=price(bank[split][ix], prob[:, :8] + np.pad(prob[:, 8:], ((0, 0), (3, 1))), bank["illegal"][ix]),
            )
            for name, scale in (("refit", 0), ("weak", 0.5), ("type", 2.0)):
                table = np.zeros_like(t, dtype=float)
                extra = np.concatenate([delta, detail * scale], 2)
                for train, test in zip(tr[:, s], te[:, s], strict=True):
                    a1 = np.flatnonzero(train)
                    b1 = np.flatnonzero(test)
                    xx, st = m.transform(state, a1)
                    beta = m.logistic(np.c_[xx, extra[a1, obs[a1]]], y[a1], penalty=120)
                    logits = (st(state[b1]) @ beta[:-8])[:, None] + extra[b1] @ beta[-8:]
                    table[b1] = np.where((t[b1] > 0) & (c[b1] > 0), m.expit(logits), (c[b1] == 0).astype(float))
                odds[name] = price(table, prob, illegal)
            costs = {k: np.c_[(p - y) ** 2, -np.log(np.where(y, p, 1 - p).clip(1e-8))] for k, p in odds.items()}
            for ref in ("refit", "fixed"):
                score(rows, d, plan, split, "price", costs, ["win", "log"], ref)
    pd.DataFrame(rows).to_csv(OUT / "crocoitezirconprice.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
