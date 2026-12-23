"""Predict the casualty margin and trade within two seconds of impact.
Use the reported damage amount in both direct and conditional prices.
Also test the training-only contribution of a realized trade, using
predicted trade probability to average both links at test. This
factorizes trade and margin incorrectly if they are dependent.
"""

import numpy as np
import pandas as pd
from crocoiteonsetloss16 import FILE, exchange
from crocoiteonsetnet16 import degrees, rays
from crocoiteonsetprice16 import at, data, g, m, margin, plans, price, state, targets
from crocoitescore16 import e


def main():
    d, z, bank = data(FILE)
    x = state(d, z)["report"]
    a = at(z, -1)
    q = np.arange(len(x))
    i, j = z["i"], z["j"]
    fatal = z["dmg"] >= a[q, j, 5]
    y = targets(z)[0]
    death = y[:, :, 3] * z["live"]
    delta = death[:, 5:].sum(1) - death[:, :5].sum(1)
    trade, _ = exchange(z)
    win = d.win.to_numpy()[z["r"]].astype(float)
    visible = rays(z)[:, 2, :, :, 0]
    aim = visible * np.exp(-degrees(a) / 10)
    near = (np.arange(10) // 5 == j[:, None] // 5) & (np.arange(10) != j[:, None])
    support = (visible[q, :, i] & near).any(1)
    units = plans(z, q >= 0)
    for name, h in dict(fatal=fatal, live=~fatal, support=support, isolated=~support).items():
        units[name] = plans(z, h)["round"]
    rows = []
    for split, cv in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        cost, direct = price(x, win, delta, cv)
        sign = np.where(j < 5, 1, -1)
        cover = np.c_[support, (aim[q, :, i] * near).max(1), aim[q, i, j], aim[q, j, i]]
        _, plus = price(np.c_[x, cover * sign[:, None]], win, delta, cv)
        pred = {k.removeprefix(split + "_"): v for k, v in bank.items() if k.startswith(split + "_")}
        losses = {}
        for name, p in pred.items():
            prob = margin(p[:, :, 3])
            t = (p[:, :, 5] * near).sum(1).clip(0, 1)
            val = (prob * cost).sum(1)
            losses[name] = np.c_[
                ((prob - np.eye(11)[delta + 5]) ** 2).sum(1),
                (t - trade.any(1)) ** 2,
                (p[q, i, 3] - death[q, i]) ** 2,
                (p[q, j, 3] - death[q, j]) ** 2,
                (val - win) ** 2,
            ]
            if name == "full":
                branch = np.zeros(len(x))
                for tr, te in zip(*cv, strict=True):
                    train, st = m.transform(x, tr)
                    n = train.shape[1]
                    b = m.logistic(np.c_[train, 4 * delta[tr], 2 * sign[tr] * trade.any(1)[tr]], win[tr], penalty=120)
                    linear = (st(x[te]) @ b[:n])[:, None] + 4 * np.arange(-5, 6) * b[n]
                    shift = 2 * b[-1] * sign[te, None]
                    joint = (1 - t[te, None]) * m.expit(linear) + t[te, None] * m.expit(linear + shift)
                    branch[te] = (joint * prob[te]).sum(1)
                scores = dict(direct=direct, cover=plus, branch=branch, blend=0.5 * (direct + val))
                for cut in (0.15, 0.25, 0.4):
                    sel = e.first_crossing(z, t, cut)
                    if not len(sel):
                        continue
                    hit = trade.any(1)[sel]
                    rows.append(
                        dict(
                            panel="alert",
                            split=split,
                            scope="first",
                            design=name,
                            endpoint="trade",
                            n=len(sel),
                            eligible=len(np.unique(z["r"])),
                            hits=hit.sum(),
                            observed=hit.mean(),
                            forecast=t[sel].mean(),
                            cut=cut,
                        )
                    )
        for scope, (r, reduce) in units.items():
            meta = d.iloc[r].reset_index(drop=True)
            err = {k: reduce(v) for k, v in losses.items()}
            for name, v in err.items():
                if name != "full":
                    g.summarize(
                        rows,
                        meta,
                        "brier",
                        split,
                        scope,
                        name + "_vs_full",
                        ["margin", "trade", "shooter", "victim", "win"],
                        v,
                        err["full"],
                    )
            for name, p in scores.items():
                g.summarize(
                    rows,
                    meta,
                    "value",
                    split,
                    scope,
                    name + "_vs_full",
                    ["win"],
                    reduce(((p - win) ** 2)[:, None]),
                    err["full"][:, [-1]],
                )
            if scope == "round":
                print(
                    split,
                    {k: v.mean(0).round(6).tolist() for k, v in err.items()},
                    {k: round(float(reduce(((p - win) ** 2)[:, None]).mean()), 6) for k, p in scores.items()},
                )
    pd.DataFrame(rows).to_csv(m.OUT / "crocoiteonsettrade.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
