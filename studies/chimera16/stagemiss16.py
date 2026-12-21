"""Paired review at the same times and among all eligible slots.

Keep the first above-threshold clock from either model in separate
audits. Rank both at each clock with lowest slot as tie-breaker.
Also compare both rankings on all clocks with multiple candidates.
Disaggregate misses by missing snapshot, death, return below 300
after crossing, and remaining below 300 throughout. Development only.
"""

import numpy as np
import pandas as pd
from commitstrict16 import compare
from history16 import OUT, development
from leanwarn16 import first
from stagekit16 import data


def main():
    d, h, _, _ = development()
    t = data()[1]
    r = t["r"]
    rd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    sec = d.seconds.to_numpy()[r]
    rows = []
    for side in (0, 1):
        with np.load(OUT / f"stagelaunch-{side}-local.npz") as f:
            i, j, p, q, y = [f[k] for k in ("i", "j", "run", "base_run", "moved")]

        def best(z, i=i, j=j):
            loc = np.lexsort((j, -z, i))
            return loc[np.unique(i[loc], return_index=True)[1]]

        a, b = best(p), best(q)
        np.testing.assert_array_equal(i[a], i[b])
        clock = i[a]
        masks = dict(
            items=first(p[a] >= 0.5, rd[clock], sec[clock]),
            base=first(q[b] >= 0.5, rd[clock], sec[clock]),
            multiple=np.flatnonzero(np.bincount(i)[clock] >= 2),
        )
        for scope, ids in masks.items():
            u, v = a[ids], b[ids]
            end = t["after"][i[u]]
            keep = (end >= 0) & t["survives"][i[u], j[u]]
            path = h[np.maximum(end, 0), -10:, j[u], :3] - h[r[i[u]], -1, j[u], :3][:, None]
            far = np.linalg.norm(path, axis=2).max(1) >= 300
            hit = y[u]
            assert not (hit & ~(keep & far)).any()
            delta = hit.astype(int) - y[v].astype(int)
            frame = d.iloc[r[i[u]]]
            rows.append(
                dict(
                    side=["T", "CT"][side],
                    scope=scope,
                    n=len(u),
                    hits=hit.sum(),
                    ref_hits=y[v].sum(),
                    different=(u != v).sum(),
                    gained=(delta > 0).sum(),
                    lost=(delta < 0).sum(),
                    missing=(end < 0).sum(),
                    died=((end >= 0) & ~keep).sum(),
                    returned=(~hit & keep & far).sum(),
                    short=(keep & ~far).sum(),
                    gain=delta.mean(),
                    **compare(frame, delta, np.ones(len(u)) / len(u)),
                )
            )
    df = pd.DataFrame(rows)
    assert (df.n == df.hits + df.missing + df.died + df.returned + df.short).all()
    df.to_csv(OUT / "stagemiss.csv", index=False)
    print(df.iloc[:, :14].to_string(index=False))


if __name__ == "__main__":
    main()
