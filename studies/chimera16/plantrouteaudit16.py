"""Fixed first 0.60 held-map calls. Conditional associations only.

Compare a living T escort and defender's route distances to called region.
Carrier excluded from escort comparison. Standardize both arms on shared
carrier range, carrier progress and live balance strata. Selection itself
uses team geometry. Static model comparisons retain the same selected calls.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts


def main():
    d, h, _, _ = development()
    data = np.load(OUT / "plantcall-maps-local.npz")
    ix = data["ix"]
    assert (ix < len(load_forecasts()[0])).all()
    p = data["full"][:, 1:]
    keep = d.iloc[ix].reset_index(drop=True)
    loc = keep[p.max(1) >= 0.6].sort_values("seconds").drop_duplicates(["series", "demo", "round"]).index.to_numpy()
    r = ix[loc]
    site = data["order"][loc, p[loc].argmax(1)]
    assert len(r) == 291 and (site == data["order"][loc, 0]).all()
    c = np.load(OUT / "inventory-local.npy", mmap_mode="r")[r, -1, :5, 0].argmax(1)
    outside = np.load(OUT / "zones-local.npy", mmap_mode="r")[r, -1, c] == 0
    dist = np.load(OUT / "forkpath-local.npz")["dist"]
    live = h[r, -1, :, 5] > 0
    escort = live.copy()
    escort[np.arange(len(c)), c] = False
    both = escort[:, :5].any(1) & live[:, 5:].any(1)
    paths = dist[r, site, :, :, 0]
    a = np.arange(len(r))
    bomb = paths[a, -1, c]
    gain = paths[a, 0, c] - bomb
    number = live[:, :5].sum(1) - live[:, 5:].sum(1)
    simple = pd.factorize(pd.MultiIndex.from_arrays([bomb // 400, gain >= 150, np.sign(number)]))[0]

    def race(x):
        return np.where(escort[:, 5:], x[:, 5:], np.inf).min(1) - np.where(escort[:, :5], x[:, :5], np.inf).min(1)

    now = race(paths[:, -1])
    prior = race(paths[:, 0])
    tests = dict(
        escort_tight=now > 0,
        escort=now > 0,
        straight=race(dist[r, site, -1, :, 1]) > 0,
        other=race(dist[r, 1 - site, -1, :, 0]) > 0,
        motion=now > prior,
        carrier=np.where(live[:, 5:], paths[:, -1, 5:], np.inf).min(1) > bomb,
    )
    motion = np.load(OUT / "plantmotion-maps-local.npz")
    np.testing.assert_allclose(motion["full"], data["full"])
    lag = np.load(OUT / "plantregion-local.npz")["delay"][r]
    correct = np.load(OUT / "plantfloor-local.npz")["region"][r] == site
    y = (lag <= 20) & correct
    assert outside.sum() == 245 and y[outside].sum() == 178
    win = d.win.to_numpy()[r]
    ref = np.load(OUT / "territorymix-maps-local.npz")["incumbent"][r]
    tight = pd.factorize(
        pd.MultiIndex.from_arrays([simple, d.seconds.to_numpy()[r] // 40, p[loc, 0] >= 0.75, ref >= 0.5])
    )[0]
    rows = []
    for scope, mask in [("all", np.ones(len(r), bool)), ("outside", outside)]:
        for key, flag in tests.items():
            strata = tight if key == "escort_tight" else simple
            valid = mask if key == "carrier" else mask & both
            left = valid & flag
            right = valid & ~flag
            l = np.bincount(strata, weights=left)[strata]
            b = np.bincount(strata, weights=right)[strata]
            for arm, wt in dict(
                t=left,
                ct=right,
                matched_t=left * np.minimum(l, b) / l.clip(min=1),
                matched_ct=right * np.minimum(l, b) / b.clip(min=1),
            ).items():
                if not wt.sum():
                    continue
                w = wt / wt.sum()
                summary = {}
                for model in ("full", "static", "carrier_move", "attack", "no_ct_move"):
                    prob = motion[model][loc, 1]
                    summary[model] = w @ ((y - prob) ** 2)
                rows.append(
                    dict(
                        scope=scope,
                        signal=key,
                        arm=arm,
                        calls=(w > 0).sum(),
                        mass=wt.sum(),
                        series=d.iloc[r[w > 0]].series.nunique(),
                        carrier_range=w @ bomb,
                        advance=w @ gain,
                        plant10=w @ (y & (lag <= 10)),
                        plant20=w @ y,
                        early=w @ (y & (lag >= 5)),
                        t_win=w @ win,
                        t_forecast=w @ ref,
                        residual=w @ (win - ref),
                        **summary,
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "plantrouteaudit.csv", index=False)


if __name__ == "__main__":
    main()
