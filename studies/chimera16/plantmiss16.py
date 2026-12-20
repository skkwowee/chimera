"""Describe outcomes after first 60% regional call per scored development round.
Filter for outside only after selecting first call. Times and wins are labels.
Later regional agreement uses the original call-time historical centers.
"""

import numpy as np
import pandas as pd
from history16 import DEST, OUT, load_forecasts


def main():
    dev = load_forecasts()[0]
    labels = np.load(OUT / "plantregion-local.npz")
    inv = np.load(OUT / "inventory-local.npy", mmap_mode="r")
    zone = np.load(OUT / "zones-local.npy", mmap_mode="r")
    rows = []
    for split in ("maps", "teams"):
        cache = np.load(OUT / f"plantcall-{split}-local.npz")
        p = cache["full"][:, 1:]
        choices = dev.iloc[cache["ix"]].reset_index(drop=True)
        first = (
            choices[p.max(1) >= 0.6]
            .sort_values("seconds")
            .drop_duplicates(["series", "demo", "round"])
            .index.to_numpy()
        )
        ix = cache["ix"][first]
        call = cache["order"][first, p[first].argmax(1)]
        outside = zone[ix, -1, inv[ix, -1, :5, 0].argmax(1)] == 0
        d = dev.iloc[ix].reset_index(drop=True)
        win = d.win.to_numpy() == 1
        delay = labels["delay"][ix]
        planted = np.isfinite(delay)
        for (series, demo), j in d.groupby(["series", "demo"]).indices.items():
            clock = np.load(DEST / "clock_local" / f"{series}_{demo}.npy")
            tick = clock[d["round"].to_numpy()[j] - 1, 0]
            np.testing.assert_array_equal(np.isfinite(tick), planted[j])
            np.testing.assert_allclose(
                tick[planted[j]] / 64 - d.seconds.to_numpy()[j][planted[j]], delay[j][planted[j]]
            )
        ontime = delay <= 20
        match = call == labels["region"][ix]
        if split == "maps":
            assert outside.sum() == 245 and (outside & ~ontime).sum() == 67
        for scope, g in [("all", np.ones(len(ix), bool)), ("outside", outside), ("inside", ~outside)]:
            for key, q in dict(
                calls=g,
                hit=ontime & match,
                wrong_region=ontime & ~match,
                no_plant20=~ontime,
                later=~ontime & planted,
                later_by30=~ontime & (delay <= 30),
                later_after30=(delay > 30) & planted,
                no_recorded_plant=~planted,
            ).items():
                a = g & q
                b = planted & a
                rows.append(
                    dict(
                        split=split,
                        scope=scope,
                        outcome=key,
                        calls=a.sum(),
                        series=d.series[a].nunique(),
                        t_wins=win[a].sum(),
                        ct_wins=(~win[a]).sum(),
                        t_rate=win[a].mean() if a.any() else np.nan,
                        same_region=(b & match).sum(),
                        trusted_same=(b & match & labels["trusted"][ix]).sum(),
                        median_seconds=np.median(delay[b]) if b.any() else np.nan,
                    )
                )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "plantmiss.csv", index=False)
    print(out.query("scope=='outside'").to_string(index=False))


if __name__ == "__main__":
    main()
