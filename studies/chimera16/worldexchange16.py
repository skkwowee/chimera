"""Forecast damage and responder loss from a blocked kill frame. Development only."""

import numpy as np
import pandas as pd
from worldopenvalue16 import OUT, main


def outcomes(d, k, stop, u, i, first, trade):
    with np.load(OUT / "popfire-local.npz") as z:
        log = z["events"]
    hurt = np.full((len(d), 10), -1)
    dead = np.zeros_like(hurt, bool)
    for n in np.unique(u):
        r = d.trigger_row.iloc[n]
        lo, hi = np.searchsorted(log[:, 0], [r, r + 1])
        _, tick, src, dst, gun, kind, hp = log[lo:hi].T
        dt = tick - d.trigger_tick.iloc[n]
        window = (dt > 0) & (dt <= min(stop[n], 64)) & (tick < d.trigger_plant.iloc[n])
        take = window & (kind == 0) & (gun == 1) & (dst == k[n]) & (hp > 0) & (src >= 0) & (src < 10)
        np.maximum.at(hurt[n], src[take], dt[take])
        dead[n, dst[window & (kind == 1) & (dst >= 0) & (dst < 10)]] = True
    loss = dead[u, i]
    last = hurt[u, i]
    labels = {}
    rows = []
    for scope, gate in [("post", first), ("all", np.zeros_like(first))]:
        hit = last > gate
        death = loss & (stop[u] > gate) & (gate < 64)
        assert not (death & trade).any()
        for event, mask in dict(
            hit=hit,
            death=death,
            hit_alive=hit & ~death,
            hit_dead=hit & death,
            death_only=death & ~hit,
            tie=death & (last == stop[u]),
            eligible=gate < 64,
        ).items():
            rows.append(dict(scope=scope, event=event, count=mask.sum(), trades=(trade & mask).sum()))
        labels[scope + "_hit"] = hit
        labels[scope + "_death"] = death
        labels[scope + "_alive"] = hit & ~death
    # Timing alone cannot establish whether an opening occurred between samples.
    missed = trade & (first > 32)
    for name, mask in dict(
        through8=stop[u] <= 8, through32=(stop[u] > 8) & (stop[u] <= 32), later=stop[u] > 32
    ).items():
        count = (missed & mask).sum()
        rows.append(dict(scope="missed", event=name, count=count, trades=count))
    pd.DataFrame(rows).to_csv(OUT / "worldexchange16_counts.csv", index=False)
    return labels


def variants(p):
    for scope in ("post", "all"):
        hit = p[scope + "_hit"]
        death = p[scope + "_death"]
        alive = p[scope + "_alive"]
        yield scope + "_hit", hit[:, None]
        yield scope + "_death", death[:, None]
        yield scope + "_pair", np.c_[hit, death]
        yield scope + "_survival", np.c_[alive, death]


if __name__ == "__main__":
    main(extension=(outcomes, variants), output="worldexchange16")
