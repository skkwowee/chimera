"""Paired first calls for window vs round training weights on development.

Keep only first threshold crossings outside the zone, no retry. Earlier
and later refer to round relative to window. Outcomes evaluated after
selection. False calls split into eventual late plants vs none recorded.
"""

import numpy as np
import pandas as pd
from history16 import OUT, load_forecasts


def main():
    d = load_forecasts()[0]
    ix = np.flatnonzero(np.load(OUT / "forkpath-local.npz")["source"][: len(d)] > 0)
    f = d.iloc[ix].reset_index(drop=True)
    rid = f.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    nr = rid.max() + 1
    inv = np.load(OUT / "inventory-local.npy", mmap_mode="r")[ix, -1, :5, 0]
    outside = ~np.load(OUT / "zones-local.npy", mmap_mode="r")[ix, -1, inv.argmax(1)].astype(bool)
    lag = np.load(OUT / "plantregion-local.npz")["delay"][ix]
    sec = f.seconds.to_numpy()
    check = pd.read_csv(OUT / "plantweightcalls.csv")
    rows = []
    for split in ("teams", "maps"):
        data = np.load(OUT / f"plantweight-{split}-local.npz")
        models = ["window", "round"]
        calls = np.full((2, nr), -1, int)
        inside = np.zeros_like(calls, bool)
        for k, name in enumerate(models):
            yes = np.flatnonzero(data[name][:, 1] >= 0.6)
            yes = yes[np.argsort(sec[yes], kind="stable")]
            first = yes[np.unique(rid[yes], return_index=True)[1]]
            keep = first[outside[first]]
            calls[k, rid[keep]] = keep
            inside[k, rid[first]] = ~outside[first]
            ref = check[(check.split == split) & (check.model == name)].iloc[0]
            np.testing.assert_array_equal(
                [len(keep), (lag[keep] <= 20).sum(), ((lag[keep] <= 20) & (lag[keep] >= 5)).sum()],
                ref[["calls", "hits", "early"]].to_numpy(),
            )
        active = calls >= 0
        both = active.all(0)
        dt = sec[calls[1]] - sec[calls[0]]
        hit = active & (lag[calls] <= 20)
        useful = hit & (lag[calls] >= 5)
        for label, q in dict(
            all=active.any(0),
            gained=active[1] & ~active[0],
            lost=active[0] & ~active[1],
            same=both & (dt == 0),
            earlier=both & (dt < 0),
            later=both & (dt > 0),
            shared=both,
            neither=~active.any(0),
        ).items():
            for k, name in enumerate(models):
                valid = q & active[k]
                ids = calls[k, valid]
                t = lag[ids]
                success = t[t <= 20]
                rows.append(
                    dict(
                        split=split,
                        comparison=label,
                        model=name,
                        rounds=q.sum(),
                        calls=len(t),
                        first_inside=inside[k, q].sum(),
                        hits=len(success),
                        precision=len(success) / len(t) if len(t) else np.nan,
                        false_alerts=(t > 20).sum(),
                        later_plant=((t > 20) & np.isfinite(t)).sum(),
                        no_plant=np.isinf(t).sum(),
                        lead5=(success >= 5).sum(),
                        lead10=(success >= 10).sum(),
                        median_lead=np.median(success) if len(success) else np.nan,
                        median_change=np.median(dt[q & both]) if (q & both).any() else np.nan,
                        unique_hit=(q & hit[k] & ~hit[1 - k]).sum(),
                        unique_early=(q & useful[k] & ~useful[1 - k]).sum(),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "plantdisagree.csv", index=False)


if __name__ == "__main__":
    main()
