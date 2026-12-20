"""Distinguish route-order changes from genuine far-side plant outcomes.

All switch labels are retrospective. A strict switch here means the actual
planter carried continuously at five samples through cutoff, both rankings
favored the other region by >=300 units, and the terminal label is trusted.
No evidence of intent to change sites is implied.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts


def main():
    d = development()[0]
    n = len(load_forecasts()[0])
    rd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    lab = np.load(OUT / "objective-labels-local.npy", mmap_mode="r")[:, :, 0]
    a, b = np.where(lab > 0)
    owner = np.full(rd.max() + 1, -1, int)
    owner[rd[a]] = b
    np.testing.assert_array_equal(owner[rd[a]], b)
    paths = np.load(OUT / "forkpath-local.npz")
    ix = np.flatnonzero(paths["source"] > 0)
    dist = paths["dist"][ix]
    inv = np.load(OUT / "inventory-local.npy", mmap_mode="r")[ix, -5:, :5, 0]
    c = inv[:, -1].argmax(1)
    r = np.arange(len(ix))
    prior = inv[:, 0].argmax(1)
    known = inv[:, 0].sum(1) == 1
    stable = (inv[r, :, c] > 0).all(1)
    now = dist[r, :, -1, c, :]
    near = now.argmin(1)
    margin = abs(now[:, 0] - now[:, 1])
    prev = dist[r, :, 0, prior, 0].argmin(1)
    labels = np.load(OUT / "plantregion-local.npz")
    delay = labels["delay"][ix]
    event = delay <= 20
    trusted = labels["trusted"][ix] & event
    site = labels["region"][ix]
    far = event & (near[:, 0] != site)
    straight_far = event & (near[:, 1] != site)
    agree = near[:, 0] == near[:, 1]
    same = owner[rd[ix]] == c
    wide = margin.min(1) >= 300
    strict = trusted & far & agree & wide & same & stable
    assert (event & (ix < n)).sum() == 919
    rows = []
    for split in ["teams", "maps", "extra"]:
        use = ix >= n if split == "extra" else ix < n
        tests = dict(
            all=use,
            trusted=use & trusted,
            agree=use & agree,
            disagree=use & ~agree,
            wide=use & wide & agree,
            stable=use & stable,
            prior_flip=use & known & (prev != near[:, 0]),
            changed=use & known & (prior != c),
            early=use & (delay > 10) & event,
        )
        p = np.full((len(ix), 3), np.nan)
        for mapname in sorted(d["map"].unique()):
            tests["map_" + mapname] = use & (d["map"].to_numpy()[ix] == mapname)
        tests["route_narrow"] = use & (margin[:, 0] < 300)
        tests["line_narrow"] = use & (margin[:, 1] < 300)
        if split != "extra":
            pred = np.load(OUT / f"plantcall-{split}-local.npz")
            np.testing.assert_array_equal(pred["ix"], ix[use])
            np.testing.assert_array_equal(pred["order"][:, 0], near[use, 0])
            p[use] = pred["full"]
            tests["prefer_far"] = use & (p[:, 2] > p[:, 1])
            for k in (20, 50, 100):
                top = np.argsort(-p[:, 2], kind="stable")[:k]
                tests[f"top{k}"] = np.isin(r, top)
            first = d.iloc[ix].reset_index(drop=True)
            calls = (
                first[use & (p[:, 1:].max(1) >= 0.6)]
                .sort_values("seconds")
                .drop_duplicates(["series", "demo", "round"])
                .index
            )
            tests["first60"] = np.isin(r, calls)
        for name, q in tests.items():

            def count(z, q=q):
                return (q & z).sum()

            rows.append(
                dict(
                    split=split,
                    scope=name,
                    windows=q.sum(),
                    plants=count(event),
                    far=count(far),
                    far_rounds=len(np.unique(rd[ix[q & far]])),
                    straight_far=count(straight_far),
                    prior_known=count(event & known),
                    prior_far=count(event & known & (prev != site)),
                    trusted_far=count(trusted & far),
                    trusted_far_both=count(trusted & far & agree),
                    far_same_planter=count(far & same),
                    far_unknown=count(far & (owner[rd[ix]] < 0)),
                    far_stable=count(far & stable),
                    strict=count(strict),
                    strict_rounds=len(np.unique(rd[ix[q & strict]])),
                    predicted_far=p[q, 2].sum() if split != "extra" else np.nan,
                    max_far=p[q, 2].max() if q.any() and split != "extra" else np.nan,
                    far_preferred=count(far & (p[:, 2] > p[:, 1])) if split != "extra" else np.nan,
                    far_lead=np.median(delay[q & far]) if count(far) else np.nan,
                )
            )
    pd.DataFrame(rows).to_csv(OUT / "plantfar.csv", index=False)


if __name__ == "__main__":
    main()
