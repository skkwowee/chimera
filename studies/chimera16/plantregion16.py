"""Future labels only. Delay to recorded plant and nearest prior objective group.

Assignment uses the planter's reported XYZ, never supplied to the predictor.
Groups come from forkpath16 before accumulating the round being evaluated.
Anonymous 0/1 identifiers follow forkpath order, not fixed site identities.
No future plant has infinite delay. Missing region labels use -1.
"""

import numpy as np
import pandas as pd
from forkpath16 import regions
from history16 import DEST, OUT, development, load_forecasts


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    events = np.full((len(d), 4), np.nan)
    for (series, demo), ix in d.groupby(["series", "demo"]).indices.items():
        log = np.load(DEST / "clock_local" / f"{series}_{demo}.npy")
        events[ix] = log[d["round"].to_numpy()[ix] - 1]
    age = events[:, 0] / 64 - d.seconds.to_numpy()
    delay = np.where(age > 0, age, np.inf)
    immediate = np.load(OUT / "objective-labels-local.npy")[:, :, 0].max(1)
    np.testing.assert_array_equal(np.where(delay <= 5, delay * 64, 0), immediate)
    zone = np.load(OUT / "zones-local.npy", mmap_mode="r").astype(bool)
    inv = np.load(OUT / "inventory-local.npy", mmap_mode="r")[:, -1, :5, 0]
    source = np.zeros(len(d), int)
    distance = np.full((len(d), 2), np.inf)
    cached = np.load(OUT / "forkpath-local.npz")
    line = cached["dist"][:, :, -1, :, 1]
    for _, tree, _, use, number, groups in regions(d, h, zone, inv):
        assert not source[use].any()
        source[use] = number - 1
        ix = use[np.isfinite(delay[use]) & np.isfinite(events[use, 1:]).all(1)]
        for k, roots in enumerate(groups):
            anchors = tree.__class__(tree.data[roots])
            np.testing.assert_allclose(anchors.query(h[use, -1, :, :3])[0], line[use, k], atol=1e-3)
            distance[ix, k] = anchors.query(events[ix, 1:])[0]
    np.testing.assert_array_equal(source, cached["source"])
    assert (source < d["round"].to_numpy()).all()
    eligible = source > 0
    nearest = distance.min(1)
    ok = np.isfinite(nearest)
    region = np.where(ok, distance.argmin(1), -1).astype(np.int8)
    margin = np.zeros(len(d))
    margin[ok] = abs(distance[ok, 0] - distance[ok, 1])
    trusted = ok & (margin >= 300) & (nearest <= 600)
    rows = []
    for split, g in [("scored", np.arange(len(d)) < n), ("extra", np.arange(len(d)) >= n)]:
        for seconds in (5, 10, 20, 40, np.inf):
            q = g & eligible & np.isfinite(delay) & (delay <= seconds)
            z = q & ok
            rows.append(
                dict(
                    split=split,
                    seconds=seconds,
                    eligible=(g & eligible).sum(),
                    plants=q.sum(),
                    rounds=len(d[q].drop_duplicates(["series", "demo", "round"])),
                    unavailable=(q & ~ok).sum(),
                    group0=(q & (region == 0)).sum(),
                    group1=(q & (region == 1)).sum(),
                    trusted=(q & trusted).sum(),
                    far=(z & (nearest > 600)).sum(),
                    ambiguous=(z & (margin < 300)).sum(),
                    median_distance=np.median(nearest[z]),
                    median_margin=np.median(margin[z]),
                )
            )
    print(pd.DataFrame(rows).to_string(index=False), flush=True)
    assert ((delay[:n] <= 20) & eligible[:n]).sum() == 919
    np.savez(OUT / "plantregion-local.npz", delay=delay, region=region, trusted=trusted)
    pd.DataFrame(rows).to_csv(OUT / "plantregion.csv", index=False)


if __name__ == "__main__":
    main()
