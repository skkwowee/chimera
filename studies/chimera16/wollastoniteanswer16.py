"""Wollastonite. Does anticipating a trade change the round forecast?

Use five prices conditional on roster strength, who loses the first
gun duel, and whether the killer is traded within 96 ticks. Hold the
first-event forecasts fixed when testing the value of including
the trade. Conditional metrics use the actual first pair only to
select which precomputed distribution to evaluate. Do not pass its
identity or timing to the round model. Development spectator study.
"""

import numpy as np
import pandas as pd
from bustamiteprice16 import FILE as PRIOR
from bustamiteprice16 import development, e, g, m
from wollastonitetrade16 import FILE


def read():
    with np.load(PRIOR) as f:
        z = {k: f[k] for k in ("r", "u", "t", "core", "margin", "win", "first", "live")}
    with np.load(FILE) as f:
        q = dict(f)
    for k in ("r", "u", "t"):
        np.testing.assert_array_equal(z[k], q[k])
    return z, q


def goals(q):
    first = q["first"]
    response = q["reply"]
    victim = (first - 1) // 5
    done = first > 0
    yes = response > 0
    same = victim // 5 == q["u"] // 5
    price = np.where(done, 1 + same.astype(int) + 2 * yes, 0)
    named = np.where(yes, 1 + 5 * (victim // 5) + (response - 1) % 5, 0)
    return price, named


def prices(z, cv, price):
    core = np.c_[z["core"], z["margin"]]
    win = z["win"].astype(float)
    tables = []
    for code, n in ((np.where(price > 2, price - 2, price), 3), (price, 5)):
        flags = 4 * np.eye(n)[:, 1:]
        table = np.empty((len(win), n))
        for tr, te in zip(*cv, strict=True):
            x, st = m.transform(core, tr)
            b = m.logistic(np.c_[x, flags[code[tr]]], win[tr], penalty=120)
            table[te] = m.expit((st(core[te]) @ b[: x.shape[1]])[:, None] + flags @ b[x.shape[1] :])
        tables.append(table)
    return tables


def decode(p, z):
    first = p[:, :51].astype(float)
    named = p[:, 51:61].astype(float)
    pair = first[:, 1:].reshape(-1, 10, 5)
    loss = pair.sum(2)
    same = np.arange(10) // 5 == z["u"][:, None] // 5
    victim = np.c_[first[:, 0], loss]
    source = np.c_[first[:, 0], pair[:, 5:].sum(1), pair[:, :5].sum(1)]

    def side(x):
        return np.c_[(x * ~same).sum(1), (x * same).sum(1)]

    base = side(loss)
    answer = side(named)
    full = np.c_[first[:, 0], base - answer, answer]
    assert full.min() > -1e-6
    np.testing.assert_allclose(full.sum(1), 1, atol=1e-6)
    return dict(
        victim=victim,
        source=source,
        pair=first,
        none=first[:, 0],
        trade=named.sum(1),
        name=np.c_[1 - named.sum(1), named],
        early=p[:, 61],
        late=p[:, 62],
        base=np.c_[first[:, 0], base],
        full=full,
    )


def main():
    z, q = read()
    d = development()[0]
    r = z["r"]
    meta = d.iloc[r].reset_index(drop=True)
    price, named = goals(q)
    first = q["first"]
    valid = first > 0
    source = np.where(valid, 1 + 5 * (((first - 1) // 25) == 0) + (first - 1) % 5, 0)
    reply = q["reply"]
    truth = dict(
        victim=np.eye(11)[np.where(valid, 1 + (first - 1) // 5, 0)],
        source=np.eye(11)[source],
        pair=np.eye(51)[first],
        none=~valid,
        trade=reply > 0,
        name=np.eye(11)[named],
        early=(reply > 0) & (reply <= 5),
        late=reply > 5,
        base=np.eye(3)[np.where(price > 2, price - 2, price)],
        full=np.eye(5)[price],
    )
    rows = []
    for split, cv in g.clocks(d, dict(r=np.array([], int)), r):
        cost = prices(z, cv, price)
        loss = {}
        cond = {}
        for k, p in q.items():
            if not k.startswith(split + "_"):
                continue
            key = k.split("_")[1]
            v = decode(p, z)
            errors = []
            for target, y in truth.items():
                a = (v[target].astype(float) - y) ** 2
                errors.append(a.sum(1) if a.ndim == 2 else a)
            for target, table in zip(("base", "full"), cost, strict=True):
                errors.append(((v[target] * table).sum(1) - z["win"]) ** 2)
            loss[key] = np.column_stack(errors)
            c = p[:, 63:].astype(float)
            np.testing.assert_allclose(c.sum(1), 1, atol=1e-6)
            cond[key] = np.c_[((c - np.eye(11)[reply]) ** 2).sum(1), (1 - c[:, 0] - (reply > 0).astype(float)) ** 2]
        for scope, i in (
            ("all", np.arange(len(r))),
            ("first", e.first_crossing(z, np.ones(len(r)), 0)),
            ("after", np.flatnonzero(z["first"])),
        ):
            for key in loss:
                if key == "paired":
                    continue
                label = key + "_vs_paired"
                g.summarize(
                    rows,
                    meta.iloc[i],
                    "brier",
                    split,
                    scope,
                    label,
                    [*truth, "win", "win_trade"],
                    loss[key][i],
                    loss["paired"][i],
                )
                j = i[valid[i]]
                g.summarize(
                    rows,
                    meta.iloc[j],
                    "conditional",
                    split,
                    scope,
                    label,
                    ["timed_name", "any"],
                    cond[key][j],
                    cond["paired"][j],
                )
            g.summarize(
                rows,
                meta.iloc[i],
                "price",
                split,
                scope,
                "base_vs_trade",
                ["win"],
                loss["paired"][i, -2:-1],
                loss["paired"][i, -1:],
            )
        print(split, loss["paired"].mean(0), flush=True)
    pd.DataFrame(rows).to_csv(m.OUT / "wollastoniteanswer.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
