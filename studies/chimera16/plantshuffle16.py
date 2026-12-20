"""Expected loss after shuffling held-out adjustments within comparable snapshots.
Diagnostic only. No surrogate predictions are used to train or issue alerts.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from order16 import interval, weights


def main():
    dev = load_forecasts()[0]
    d, h, _, _ = development()
    ix = np.flatnonzero(np.load(OUT / "forkpath-local.npz")["source"][: len(dev)] > 0)
    live = h[ix, -1, :, 5] > 0
    balance = np.sign(live[:, :5].sum(1) - live[:, 5:].sum(1))
    y = dev.win.to_numpy()
    w = weights(dev)
    rows = []
    for split in ("teams", "maps"):
        old = np.load(OUT / f"plantcompete-{split}-local.npz")
        ref = np.load(OUT / f"territorymix-{split}-local.npz")["incumbent"]
        new = np.load(OUT / f"plantfactor-{split}-local.npz")
        score = np.load(OUT / f"plantweight-{split}-local.npz")["window"][:, 1]
        strata = pd.DataFrame(
            dict(
                series=d.series.to_numpy()[ix], time=d.seconds.to_numpy()[ix] // 20, balance=balance, plant=score // 0.2
            )
        )
        for key, delta in dict(
            team=new["full_ww"] - new["direct_w"],
            roles=(old["win_compete"] - old["win_direct"]).ravel(),
            versus_binary=(old["win_compete"] - old["win_plant"]).ravel(),
        ).items():
            change = delta * 0.5
            real = (np.clip(ref[ix] + change, 0, 1) - y[ix]) ** 2
            gain = np.zeros(len(dev))
            gain[ix] = (ref[ix] - y[ix]) ** 2 - real
            by = (
                pd.DataFrame(dict(series=dev.series, value=w * gain, mass=w))
                .groupby("series")
                .sum()
                .sort_values("value")
            )
            trim = by.iloc[:-2]
            for size in (3, 4):
                groups = strata.groupby(list(strata.columns[:size])).indices
                expected = np.full(len(ix), np.nan)
                for r in groups.values():
                    j = ix[r]
                    expected[r] = ((np.clip(ref[j, None] + change[None, r], 0, 1) - y[j, None]) ** 2).mean(1)
                assert np.isfinite(expected).all()
                gap = np.zeros(len(dev))
                gap[ix] = expected - real
                rows.append(
                    dict(
                        split=split,
                        model=key,
                        match_plant=size == 4,
                        movable=sum(len(r) for r in groups.values() if len(r) > 1),
                        transfer=w @ gain,
                        omit_top_two=trim.value.sum() / trim.mass.sum(),
                        shuffled=w @ (gain - gap),
                        **interval(dev, w, gap),
                    )
                )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "plantshuffle.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
