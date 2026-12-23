"""First disagreement with the estimated nearest site per eligible round.
Teams and maps are independent refits on the same development rounds."""

import numpy as np
import pandas as pd
from crocoitecoralscore16 import CUE, FILE, OUT, PLANT, ROUTE, development, sample


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as a, np.load(ROUTE) as f, np.load(PLANT) as b, np.load(CUE) as c:
        s = f["s"]
        for v in (a, b, c):
            np.testing.assert_array_equal(s, v["s"])
        y = a["site"]
        ids, r = np.unique(z["r"][s], return_inverse=True)
        tick = z["t"][s] + 32
        held, active, zone = f["held"].transpose(2, 0, 1)
        early = held.any(1) & ~(held & zone).any(1) & ~active.any(1)
        dist = f["dist"][np.arange(len(s)), 10 + held.argmax(1), :, 0]
        nearest = dist.argmin(1)
        for split in ("strict", "teams", "maps"):
            p = b[split + "_stillplant"]
            for mode in ("full", "attack", "visual", "team"):
                q = (c if mode == "visual" else a)[split + "_" + mode]
                side = (q > 0.5).astype(int)
                for cut in (0.5, 0.65, 0.8):
                    j = np.flatnonzero(early & (nearest != side) & (np.maximum(q, 1 - q) >= cut))
                    j = j[tick[j].argsort(kind="stable")]
                    j = j[np.unique(r[j], return_index=True)[1]]
                    ok = j[y[j] < 2]
                    if not len(ok):
                        continue
                    hit = y[ok] == side[ok]
                    series, inv = np.unique(d.series.to_numpy()[ids[r[ok]]], return_inverse=True)
                    draws = np.random.default_rng(71).integers(len(series), size=(3000, len(series)))
                    pct = np.bincount(inv, weights=hit)[draws].sum(1) / np.bincount(inv)[draws].sum(1)
                    lo, hi = np.quantile(pct, [0.025, 0.975])
                    rows.append(
                        dict(
                            split=split,
                            mode=mode,
                            cut=cut,
                            total=len(ids),
                            alerts=len(j),
                            plants=len(ok),
                            correct=hit.sum(),
                            series=len(series),
                            conditional=hit.mean(),
                            low=lo,
                            high=hi,
                            joint=hit.sum() / len(j),
                            forecast=(np.maximum(q[j], 1 - q[j]) * p[j]).mean(),
                            median_seconds=np.median(f["wait"][ok] / 64),
                            median_gap=np.median(abs(dist[j, 0] - dist[j, 1])),
                        )
                    )
                    if (split, mode, cut) == ("strict", "full", 0.65):
                        for u in (ok[hit], ok[~hit]):
                            if len(u):
                                i = u[0]
                                print(
                                    d.iloc[ids[r[i]]][["map", "round"]].to_dict(),
                                    tick[i],
                                    p[i],
                                    q[i],
                                    y[i],
                                    dist[i],
                                    f["wait"][i] / 64,
                                )
    pd.DataFrame(rows).to_csv(OUT / "crocoitecoralpivot.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
