"""Distinguish current equipment, prior equipment and within-demo calibration."""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from order16 import interval, weights
from scipy.special import expit, logit


def main():
    dev = load_forecasts()[0].reset_index(drop=True)
    n = len(dev)
    h = development()[1][:n]
    y = dev.win.to_numpy()
    w = weights(dev)
    keys = ["series", "demo", "round"]
    first = dev.groupby(keys).seconds.transform("idxmin").to_numpy()
    assert (dev.seconds.to_numpy()[first] <= dev.seconds.to_numpy()).all()
    live = h[:, -1, :, 5] > 0
    count = live.reshape(n, 2, 5).sum(2)
    parity = (count[:, 0] == count[:, 1]) & (h[:, -1, 0, 13] == 0)

    def equipment(x):
        alive = x[:, :, 5] > 0
        return (x[:, :, 7] * alive).reshape(n, 2, 5).sum(2) / alive.reshape(n, 2, 5).sum(2).clip(min=1)

    def signal(gear):
        return (gear.min(1) >= 4000).astype(float) - (gear.min(1) < 1500)

    gear = equipment(h[:, -1])
    z = signal(gear)
    flags = dict(
        current=z,
        earliest=z[first],
        previous=signal(equipment(h[:, -5])),
        richest=signal(np.repeat(gear.max(1)[:, None], 2, axis=1)),
        continuous=((gear.min(1) - 2750) / 1250).clip(-1, 1),
    )
    # Shuffle equipment offsets only for the placebo. Never use reassigned values as a deployable forecast.
    groups = dev[parity].groupby(["series", "demo", count[parity, 0], dev.seconds.to_numpy()[parity] // 30]).groups
    rng = np.random.default_rng(16018)
    perm = np.tile(z, (100, 1))
    for ix in groups.values():
        perm[:, ix] = rng.permuted(perm[:, ix], axis=1)
    rows = []
    for split in ("teams", "maps"):
        raw = np.load(OUT / f"phasepatch-{split}-local.npz")
        base = raw["ref"]

        def gain(v, base=base):
            p = np.where(parity & (v != 0), expit(logit(base.clip(1e-7, 1 - 1e-7)) + 0.1 * v), base)
            return (base - y) ** 2 - (p - y) ** 2

        np.testing.assert_allclose(gain(z), (base - y) ** 2 - (raw["buy"] - y) ** 2, atol=1e-12)
        null = gain(perm) @ w
        for k, v in flags.items():
            delta = gain(v)
            rows.append(
                dict(
                    split=split,
                    model=k,
                    changed=(parity & (v != 0)).sum(),
                    null_mean=null.mean(),
                    null_max=null.max(),
                    null_better=(null > w @ delta).sum(),
                    **interval(dev, w, delta),
                )
            )
    pd.DataFrame(rows).to_csv(OUT / "gearcheck.csv", index=False)


if __name__ == "__main__":
    main()
