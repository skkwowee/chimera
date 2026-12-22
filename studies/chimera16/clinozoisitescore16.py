"""Clinozoisite. Does weapon readiness change exchange or win scores?

Primary comparison of two-second damage over live decisions at the
injury, full mechanics versus family and ammo. Per-player errors
average live slots within each pause. Also report equally weighted
player decisions for selected subgroups. Aggregate Briers include
every opening, including no casualty and no trade. Hold logistic
conversion fixed between all count forecasts of a given fold.
Contrasts use the same test pauses and resample series. Spectator
development only. Later ages project timers forward from injury.
"""

import numpy as np
import pandas as pd
from andalusiteprice16 import common, prices, subset, transfer
from andalusitescore16 import OUT, bootstrap, complete, development, gold, load, project
from clinozoisitearm16 import align
from clinozoisitenet16 import MAIN, SPLITS, TEST, path

SLOT = dict(shot=3, hit=6, fast=5, kept=8, kill=7, trade=10, death=2)


def read(z, file):
    with np.load(file) as f:
        for c in ("r", "v", "tick", "age"):
            np.testing.assert_array_equal(z[c], f[c])
        return {k: f[k].astype(float) for k in ("q", "loss", "trader", "live_return", "first", "direct", *SLOT)}


def prices_by_age(z, s):
    rates = {}
    for age in (0, 16, 32):
        t = subset(z, z["age"] == age)
        rates[age] = prices(t, s, common(t))
    return rates


def predict(z, o, rates):
    q = o["q"]
    np.testing.assert_allclose(q.sum(1), 1, atol=2.0e-6)
    p = dict(
        first=o["first"],
        loss=o["loss"],
        trader=complete(o["trader"]),
        live_return=complete(o["live_return"]),
        counts=q,
        swing=project(z, q),
        direct=o["direct"],
        win=np.zeros(len(q)),
    )
    for age, (_, roll) in rates.items():
        m = z["age"] == age
        p["win"][m] = roll(q[m])
    p.update({k: o[k] for k in SLOT})
    return p


def truth(z):
    y = gold(z)
    y.update({k: z["ten_y"][:, :, j] for k, j in SLOT.items()})
    y["win"] = z["win"]
    return y


def costs(z, y, p):
    err = {}
    for k, v in p.items():
        e = (v - y[k]) ** 2
        if k in SLOT:
            e = (e * z["ten_live"]).sum(1) / z["ten_live"].sum(1)
        elif e.ndim == 2:
            e = e.sum(1)
        err[k] = e
    err["rank"] = (p["trader"][:, :10].argmax(1) == y["trader"].argmax(1)).astype(float)
    return err


def main():
    z = transfer(load())
    d = development()[0]
    info = align(z)
    y = truth(z)
    scope = {}
    for age in (0, 16, 32):
        all_ = np.flatnonzero(z["age"] == age)
        order = all_[np.lexsort((all_, z["tick"][all_], z["r"][all_]))]
        first = order[np.r_[True, np.diff(z["r"][order]) != 0]]
        for group, ids in dict(all=all_, first=first, available=all_[info["match"][all_]]).items():
            m = ids[y["any"][ids] > 0]
            scope[age, group] = ids, bootstrap(d, z["r"][ids]), m, bootstrap(d, z["r"][m])
    sub = {}
    live = z["ten_live"] & (z["age"] == 0)[:, None]
    for k, mask in dict(
        players=live,
        waiting=live & info["loaded"] & (info["wait"] > 32),
        shooter=live & (np.arange(10) == z["ten_k"][:, None]),
        helper=live & (np.arange(10) // 5 == z["side"][:, None]) & (np.arange(10) != z["v"][:, None]),
    ).items():
        sub[k] = mask, bootstrap(d, z["r"][np.where(mask)[0]])
    rows = []
    for s in SPLITS:
        rates = prices_by_age(z, s)
        for k in MAIN + (TEST if s == "strict" else ()):
            p = predict(z, read(z, path(s, k)), rates)
            err = costs(z, y, p)
            if k == "ready":
                best = err
                full = p
                continue
            for (age, group), (ix, stat, m, rank) in scope.items():
                if group != "all" and k not in MAIN:
                    continue
                for task, v in err.items():
                    active = task == "rank"
                    ids = m if active else ix
                    a, b = best[task][ids], v[ids]
                    rows.append(
                        dict(
                            split=s,
                            age=age,
                            scope=group,
                            ref=k,
                            task=task,
                            n=len(a),
                            score=a.mean(),
                            base=b.mean(),
                            **(rank(a - b) if active else stat(b - a)),
                        )
                    )
                if k == "clock":
                    old = (rates[age][0] - y["win"][z["age"] == age]) ** 2
                    b = old[ix - np.flatnonzero(z["age"] == age)[0]]
                    a = best["win"][ix]
                    rows.append(
                        dict(
                            split=s,
                            age=age,
                            scope=group,
                            ref="material",
                            task="win",
                            n=len(a),
                            score=a.mean(),
                            base=b.mean(),
                            **stat(b - a),
                        )
                    )
            for group, (mask, stat) in sub.items():
                for task in ("shot", "fast", "hit", "trade", "death"):
                    a, b = [(pred[task][mask] - y[task][mask]) ** 2 for pred in (full, p)]
                    rows.append(
                        dict(
                            split=s,
                            age=0,
                            scope=group,
                            ref=k,
                            task=task,
                            n=len(a),
                            score=a.mean(),
                            base=b.mean(),
                            **stat(b - a),
                        )
                    )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "clinozoisitescore.csv", index=False, float_format="%.10f")
    print(out.query("age==0 and ref=='family' and scope=='players' and task=='hit'").to_string(index=False))


if __name__ == "__main__":
    main()
