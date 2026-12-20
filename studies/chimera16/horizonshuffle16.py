"""Held-out timing diagnostic for nested plant and round-end forecasts.

Compare adding both probabilities vs adding only the same fit's plant
probability to the winner model. Transfer half the winner difference to
the incumbent. As in plantshuffle16, compute exact mean squared loss over
uniform permutations within strata, including identity assignments.
No shuffled values are used for training or prospective calls.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from order16 import interval, weights


def expected_loss(ref, y, change, groups):
    expected = np.full(len(y), np.nan)
    for r in groups.values():
        shifted = np.clip(ref[r, None] + change[None, r], 0, 1)
        expected[r] = ((shifted - y[r, None]) ** 2).mean(1)
    assert np.isfinite(expected).all()
    return expected


def main():
    dev = load_forecasts()[0]
    d, h, _, _ = development()
    n = len(dev)
    ix = np.flatnonzero(np.load(OUT / "forkpath-local.npz")["source"][:n] > 0)
    assert len(ix) == 5831
    for key in ("series", "demo", "round", "seconds", "win"):
        np.testing.assert_array_equal(d[key].to_numpy()[:n], dev[key].to_numpy())
    live = h[ix, -1, :, 5] > 0
    strata = pd.DataFrame(
        dict(
            series=dev.series.to_numpy()[ix],
            time=dev.seconds.to_numpy()[ix] // 20,
            balance=np.sign(live[:, :5].sum(1) - live[:, 5:].sum(1)),
        )
    )
    y = dev.win.to_numpy()
    w = weights(dev)
    rows = []
    for split in ("teams", "maps"):
        ref = np.load(OUT / f"territorymix-{split}-local.npz")["incumbent"]
        cache = np.load(OUT / f"planthorizon-{split}-local.npz")
        if "ix" in cache:
            np.testing.assert_array_equal(cache["ix"], ix)
        for horizon in (5, 10, 20, 40):
            plant, both, single = [cache[f"{key}{horizon}"] for key in ("p", "both", "plant")]
            for p in (plant, both, single):
                assert p.shape == ix.shape and ((p >= 0) & (p <= 1)).all()
            strata["plant"] = plant // 0.2
            change = 0.5 * (both - single)
            real = (np.clip(ref[ix] + change, 0, 1) - y[ix]) ** 2
            gain = np.zeros(n)
            gain[ix] = (ref[ix] - y[ix]) ** 2 - real
            by = pd.DataFrame(dict(series=dev.series, value=w * gain, mass=w)).groupby("series").sum()
            trim = by.sort_values("value").iloc[:-2]
            for size in (3, 4):
                groups = strata.groupby(list(strata.columns[:size])).indices
                expected = expected_loss(ref[ix], y[ix], change, groups)
                gap = np.zeros(n)
                gap[ix] = expected - real
                rows.append(
                    dict(
                        split=split,
                        horizon=horizon,
                        match_plant=size == 4,
                        movable=sum(len(r) for r in groups.values() if len(r) > 1),
                        transfer=w @ gain,
                        omit_top_two=trim.value.sum() / trim.mass.sum(),
                        shuffled=w @ (gain - gap),
                        **interval(dev, w, gap),
                    )
                )
    out = pd.DataFrame(rows)
    np.testing.assert_allclose(out.transfer - out.shuffled, out.gain, atol=1e-12)
    out.to_csv(OUT / "horizonshuffle.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
