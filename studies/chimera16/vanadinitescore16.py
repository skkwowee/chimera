"""Vanadinite. Who trades the fallen carrier?
Score forecast mass for every opener, killer and responder, including
no reply. Controls keep the same first pair probability. Flat spreads
reply mass equally among living teammates, Wrong cycles those teammates.
Independent keeps the chance of a reply given the opening pair but
uses responder preferences pooled across that victim's potential killers.
"""

import numpy as np
import pandas as pd
from pyromorphitebomb16 import development, g, inventory, load, m, read
from seranditescore16 import e
from vanadinitenet16 import FILE, targets


def table(p):
    return p[:, 1:].reshape(-1, 10, 5, 6)


def feasible(z):
    a = np.arange(10)
    return z["live"][:, (a // 5 * 5)[:, None] + np.arange(5)] & (a[:, None] % 5 != np.arange(5))


def cycle(mask):
    order = np.argsort(~mask, axis=-1, kind="stable")
    rank = mask.cumsum(-1) - 1
    return np.where(
        mask, np.take_along_axis(order, (rank + 1) % mask.sum(-1, keepdims=True).clip(min=1), axis=-1), np.arange(5)
    )


def design(z, p):
    v = table(p)[:, :, :, 1:]
    ok = feasible(z)
    count = ok.sum(-1, keepdims=True)
    assert (v.sum(2)[~ok] < 1e-6).all()
    mass = v.sum(3, keepdims=True)
    avg = v.sum(2, keepdims=True)
    wrong = np.take_along_axis(v, cycle(ok)[:, :, None, :], 3)
    return dict(
        named=v,
        flat=mass * (ok / count.clip(min=1))[:, :, None, :],
        wrong=wrong,
        independent=mass * (avg / avg.sum(3, keepdims=True).clip(min=1e-20)),
    )


def labels(z):
    first, _, trade, helper, lead, end, _ = targets(z)
    victim = (first - 1) // 5
    killer = (first - 1) % 5
    return victim, killer, helper, trade, lead, end


def main():
    z, _, bank = read(FILE)
    d = development()[0]
    meta = d.iloc[z["r"]].reset_index(drop=True)
    c4, _ = inventory(z, load(z))
    held = c4.any(1)
    holder = c4.argmax(1)
    v, k, h, trade, *_ = labels(z)
    ix = np.arange(len(v))
    print(
        "trades",
        trade.sum(),
        "carrier",
        ((v == holder) & held & trade).sum(),
        "posthumous",
        (trade & ~z["live"][ix, h]).sum(),
    )
    masks = dict(
        all=ix,
        first=e.first_crossing(z, np.ones(len(v)), 0),
        after=np.flatnonzero(z["first"]),
        held=np.flatnonzero(held),
        other=np.flatnonzero(held & (holder != z["u"])),
    )
    rows = []
    for split, _ in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        p = bank[split]
        scores = {}
        for name, x in design(z, p).items():
            ps = x.sum(2)
            complete = (x * x).sum((1, 2, 3)) - 2 * trade * x[ix, v, k, h % 5] + trade
            null = p[:, 0] ** 2 - 2 * p[:, 0] * (v < 0) + (v < 0)
            none = table(p)[:, :, :, 0]
            rest = (none**2).sum((1, 2)) - 2 * ((v >= 0) & ~trade) * none[ix, v, k] + ((v >= 0) & ~trade)
            joint = complete + null + rest
            responder = ps.reshape(-1, 2, 5, 5).sum(2).reshape(-1, 10)
            no = 1 - responder.sum(1)
            err = (responder**2).sum(1) - 2 * trade * responder[ix, h] + trade + (no - ~trade) ** 2
            carrier = ps[ix, holder]
            active = trade & (v == holder) & held
            who = (carrier**2).sum(1) - 2 * active * carrier[ix, h % 5] + active + (carrier.sum(1) - active) ** 2
            scores[name] = np.c_[joint, err, who]
        print(split, {k: x[held].mean(0).round(7).tolist() for k, x in scores.items()}, flush=True)
        for scope, i in masks.items():
            for name in ("flat", "wrong", "independent"):
                n = 3 if scope in ("held", "other") else 2
                g.summarize(
                    rows,
                    meta.iloc[i],
                    "brier",
                    split,
                    scope,
                    name + "_vs_named",
                    ["triple", "responder", "carrier_reply"][:n],
                    scores[name][i, :n],
                    scores["named"][i, :n],
                )
    pd.DataFrame(rows).to_csv(m.OUT / "vanadinitescore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
