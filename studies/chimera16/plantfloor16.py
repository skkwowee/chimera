"""Sensitivity of frozen regional forecasts to stacked objective labels.
Only prior anchors define floors. Terminal coordinates are for scoring only.
Never use these outcome labels to trigger, suppress or rewrite a call.
"""

import numpy as np
import pandas as pd
from forkpath16 import regions
from history16 import DEST, OUT, development, load_forecasts


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    lab = np.load(OUT / "plantregion-local.npz")
    old = lab["region"]
    future = lab["delay"] <= 20
    zone = np.load(OUT / "zones-local.npy", mmap_mode="r").astype(bool)
    inv = np.load(OUT / "inventory-local.npy", mmap_mode="r")[:, -1, :5, 0]
    path = np.load(OUT / "forkpath-local.npz")
    eligible = path["source"] > 0
    event = eligible & future
    near = path["dist"][np.arange(len(d)), :, -1, inv.argmax(1), 0].argmin(1)
    rd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    xyz = np.full((len(d), 3), np.nan)
    for (s, demo), ix in d.groupby(["series", "demo"]).indices.items():
        xyz[ix] = np.load(DEST / "clock_local" / f"{s}_{demo}.npy")[d["round"].to_numpy()[ix] - 1, 1:]
    z = np.full((len(d), 2), np.nan)
    spread = np.zeros_like(z)
    for _, tree, _, use, number, groups in regions(d, h, zone, inv):
        assert (path["source"][use] == number - 1).all()
        for k, g in enumerate(groups):
            floors = tree.data[g, 2]
            z[use, k] = np.median(floors)
            spread[use, k] = np.ptp(floors)
    np.testing.assert_array_equal(np.isfinite(z).all(1), eligible)
    stacked = eligible & (abs(z[:, 0] - z[:, 1]) >= 240) & (spread.max(1) <= 96)
    dz = abs(xyz[:, 2, None] - z)
    compatible = stacked & np.isfinite(xyz).all(1) & (dz.min(1) <= 64)
    alt = np.where(compatible, dz.argmin(1), old)
    assert (alt[event] >= 0).all()
    changed = event & (alt != old)
    np.savez(OUT / "plantfloor-local.npz", region=alt, stacked=stacked, compatible=compatible, anchor_z=z)
    rows = []
    for split, base in [("scored", np.arange(len(d)) < n), ("extra", np.arange(len(d)) >= n)]:
        for name, group in dict(
            all=eligible, nuke=d["map"].eq("nuke").to_numpy(), other=d["map"].ne("nuke").to_numpy()
        ).items():
            mask = base & group & event
            rows.append(
                dict(
                    split=split,
                    scope=name,
                    windows=mask.sum(),
                    rounds=np.unique(rd[mask]).size,
                    stacked=(mask & stacked).sum(),
                    compatible=(mask & compatible).sum(),
                    ambiguous=(mask & ~lab["trusted"]).sum(),
                    changed=(mask & changed).sum(),
                    changed_rounds=np.unique(rd[mask & changed]).size,
                    changed_trusted=(mask & changed & lab["trusted"]).sum(),
                    old_far=(mask & (near != old)).sum(),
                    new_far=(mask & (near != alt)).sum(),
                    new_far_rounds=np.unique(rd[mask & (near != alt)]).size,
                )
            )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "plantfloor.csv", index=False)
    print(out.to_string(index=False))
    calls = []
    for split in ("teams", "maps"):
        data = np.load(OUT / f"plantcall-{split}-local.npz")
        ix = data["ix"]
        assert (ix < n).all()
        np.testing.assert_array_equal(near[ix], data["order"][:, 0])
        p = data["full"][:, 1:]
        pred = data["order"][np.arange(len(ix)), p.argmax(1)]
        use = np.flatnonzero(p.max(1) >= 0.6)
        use = use[np.argsort(d.seconds.to_numpy()[ix[use]])]
        first = use[np.unique(rd[ix[use]], return_index=True)[1]]
        outside = ~(zone[ix, -1, :5] & inv[ix].astype(bool)).any(1)
        for scope, ids in dict(all=first, outside=first[outside[first]]).items():
            r = ix[ids]
            for key, y in dict(original=old, floor=alt).items():
                hit = event[r] & (pred[ids] == y[r])
                calls.append(
                    dict(
                        split=split,
                        scope=scope,
                        assignment=key,
                        calls=len(r),
                        hits=hit.sum(),
                        wrong_region=(event[r] & ~hit).sum(),
                        no_plant=(~event[r]).sum(),
                        early=(hit & (lab["delay"][r] >= 5)).sum(),
                        precision=hit.mean(),
                    )
                )
    out = pd.DataFrame(calls)
    out.to_csv(OUT / "plantfloorcalls.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
