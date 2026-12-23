"""Refit price and direct win odds at +32. Both get the updated
pressure summary. C4, economy interactions and route caches are frozen."""

import numpy as np
import omphacitecue16 as m
import pandas as pd
from crocoitebondscore16 import context
from crocoitepursesite16 import build, g, objective
from crocoiteripostecompare16 import FILE, OUT, PRIOR, TABLE, decode, get, price, project, score, units
from crocoiteriposteupdate16 import targets, update


def main():
    z, d, a, x, _ = build()
    _, make = objective(z, d, a)
    rows = []
    with np.load(FILE) as f, np.load(TABLE) as bank, np.load(PRIOR) as old:
        b = get(f, 32)
        s = b["s"]
        ix = np.searchsorted(a["s"], s)
        np.testing.assert_array_equal(a["s"][ix], s)
        _, pressure, _ = context(z, d, 32, s)
        state = np.c_[pressure, x["both"][ix, x["pressure"].shape[1] :], make("full")[ix]]
        anchor, make_edges = update(z, targets(z), 32)
        np.testing.assert_array_equal(anchor["s"], s)
        matrix = make_edges("full")
        # Ordered T and CT attacks. Pool over all active directed pairs.
        raw = matrix.reshape(len(s), 2, 25, -1)
        valid = anchor["valid"].reshape(len(s), 2, 25, 1)
        total = (raw * valid).sum(2) / valid.sum(2).clip(1)
        peak = np.where(valid, raw, -1e5).max(2)
        fields = np.c_[total[:, 0] - total[:, 1], peak[:, 0] - peak[:, 1]]
        expanded = np.c_[state, fields]
        y = a["win"][ix]
        path = a["path"][ix]
        t, c = a["t"][ix], a["c"][ix]
        gap = np.log((t.clip(0) + 0.5) / (c.clip(0) + 0.5))
        delta = np.stack(
            [
                4 * a["margin"][ix],
                4 * (gap - gap[:, :1]),
                (a["margin"][ix] == 0) * 2.0,
                np.broadcast_to(np.array([0, 0, 0, 2, 2, 2, 2, 0]), t.shape),
            ],
            2,
        )
        ids, r = np.unique(z["r"][s], return_inverse=True)
        groups = units(
            dict(r=ids), r, dict(all=s >= 0, first=a["init"][ix], late=a["thin"][ix] <= 2, deep=a["thin"][ix] >= 3)
        )
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            table = np.zeros_like(t, dtype=float)
            direct = np.zeros_like(y)
            for train, test in zip(tr[:, s], te[:, s], strict=True):
                i = np.flatnonzero(train)
                j = np.flatnonzero(test)
                xx, transform = m.transform(state, i)
                xt = transform(state[j])
                obs = delta[i, path[i]]
                n = xx.shape[1]
                beta = m.logistic(np.c_[xx, obs], y[i], penalty=120)
                direct[j] = m.expit(xt @ m.logistic(xx, y[i], penalty=120))
                odds = m.expit((xt @ beta[:n])[:, None] + delta[j] @ beta[n:])
                table[j] = np.where((t[j] > 0) & (c[j] > 0), odds, (c[j] == 0).astype(float))
            extra = {}
            for penalty in (120, 480):
                p = np.zeros_like(y)
                for train, test in zip(tr[:, s], te[:, s], strict=True):
                    xx, st = m.transform(expanded, train)
                    p[test] = m.expit(st(expanded[test]) @ m.logistic(xx, y[train], penalty=penalty))
                extra["linear" + str(penalty)] = p
            prior = decode(old[split + "_both"][ix].astype(float))
            illegal = a["illegal"][ix]
            pred = dict(direct=direct, old=price(bank[split][ix], prior, illegal), prior=price(table, prior, illegal))
            for mode in ("hold", "frozen", "full"):
                v = project(b[split + "_" + mode].astype(float), b["feed"])["path"]
                pred[mode] = price(table, v, illegal)
                pred[mode + "mix"] = price(table, (prior + v) / 2, illegal)
                if mode == "full":
                    pred["oldtable"] = price(bank[split][ix], v, illegal)
            pred.update(extra)
            costs = {k: np.c_[(v - y) ** 2, -np.log(np.where(y, v, 1 - v).clip(1e-8))] for k, v in pred.items()}
            score(rows, d, groups, split, "price", costs, ["win", "log"], "full")
    pd.DataFrame(rows).to_csv(OUT / "crocoiteriposterich.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
