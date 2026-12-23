"""Compare sequence forecasts with folds mapping old time bins to order.
Within a round give equal weight to unique tick and role tuples,
averaging losses across simultaneous miss triggers for the same trio.
"""

import numpy as np
import pandas as pd
from crocoitefirenet16 import FILE as OLD
from crocoitefirenet16 import k
from crocoiteordernet16 import FILE, order, reports
from crocoitescore16 import development, g, labels, local, m, read

NAMES = [
    "rival",
    "helper",
    "both",
    "rival_first",
    "helper_first",
    "rival_then_help",
    "helper_then_hit",
    "reply_short",
    "helper_only",
    "tie",
]


def endpoints(p):
    def take(*j):
        return p[:, j].sum(1)

    return np.c_[
        1 - take(0, 3, 4),
        1 - take(0, 1, 2),
        p[:, 5:].sum(1),
        take(1, 2, 5, 6),
        take(3, 4, 7, 8),
        take(5, 6),
        take(7, 8),
        take(5),
        take(3, 4),
        take(9),
    ]


def lift(cv, old, y, target):
    out = np.zeros_like(target)
    for tr, te in zip(*cv, strict=True):
        freq = np.eye(9)[y[tr]].T @ target[tr]
        assert (freq.sum(1) > 0).all()
        out[te] = old[te] @ (freq / freq.sum(1, keepdims=True))
    return out


def plans(b, bank):
    now = (100 * b["r"].astype(np.int64) + bank["helper"]) * 10**7 + b["t"]
    shots = k.events()["shot"]
    n = np.searchsorted(shots, now, side="right")
    gap = np.where(n > 0, now - shots[(n - 1).clip(0)], 999)
    keys = np.c_[b["r"], b["t"], bank["player"], bank["helper"], bank["rival"]]
    _, rev, c = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    weights = 1 / c[rev.ravel()]
    result = {}
    for name, mask in dict(all=gap >= 0, quiet=gap > 32).items():
        i = np.flatnonzero(mask)
        result[name + "_rows"] = (b["r"][i], lambda v, i=i: v[i])
        ticks = np.full(int(b["r"].max()) + 1, np.inf)
        np.minimum.at(ticks, b["r"][i], b["t"][i])
        for group, j in [("round", i), ("first", i[b["t"][i] == ticks[b["r"][i]]])]:
            r, inv = np.unique(b["r"][j], return_inverse=True)
            w = weights[j] / np.bincount(inv, weights[j])[inv]

            def reduce(v, j=j, w=w, inv=inv, size=r.size):
                out = np.zeros((size, v.shape[1]))
                np.add.at(out, inv, v[j] * w[:, None])
                return out

            result[name + "_" + group] = (r, reduce)
    return result


def main():
    z, _, bank = read(FILE)
    b = local(z, bank)
    d = development()[0]
    units = plans(b, bank)
    y, _, a, h = labels(z, bank)
    s, o, u = reports(z, bank, "full")
    rows = []
    with np.load(OLD) as old:
        for key in ("r", "t", "u", "ix", "player", "helper", "rival"):
            np.testing.assert_array_equal(bank[key], old[key])
        for split, cv in g.clocks(d, dict(r=np.array([], int)), b["r"]):
            for endpoint, task, bins, classes in [
                ("full", "damage", y, order(a, h)),
                ("report", "fire", s, order(o, u)),
            ]:
                target = np.eye(10)[classes]

                def get(name, split=split):
                    return bank[split + "_" + name]

                p = get(endpoint)
                other = dict(old=lift(cv, old[split + "_" + endpoint], bins, target))
                if task == "damage":
                    names = ["direct", "base", "survival"] + (["wrong", "late"] if split == "strict" else [])
                    other.update({name: get(name) for name in names})
                    other["blend"] = (p + get("survival")) / 2
                else:
                    other["base"] = get("barereport")

                def loss(v, target=target):
                    np.testing.assert_allclose(v.sum(1), 1, atol=2e-6)
                    return np.c_[((v - target) ** 2).sum(1), (endpoints(v) - endpoints(target)) ** 2]

                err = loss(p)
                for name, q in other.items():
                    ref = loss(q)
                    for scope, (r, reduce) in units.items():
                        g.summarize(
                            rows,
                            d.iloc[r].reset_index(drop=True),
                            task,
                            split,
                            scope,
                            name + "_vs_order",
                            ["joint"] + NAMES,
                            reduce(ref),
                            reduce(err),
                        )
    pd.DataFrame(rows).to_csv(m.OUT / "crocoiteorderscore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
