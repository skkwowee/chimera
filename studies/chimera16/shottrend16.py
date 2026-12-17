"""Compare turns before and after an isolated shot bin with a matched silent target."""

import numpy as np
import pandas as pd
from history16 import DEST, OUT, development, load_forecasts
from perception16 import channels
from turnreply16 import angle, forward


def main():
    dev, _, _ = load_forecasts()
    _, h, _, _ = development()
    wall = channels(h, True)["wall"][: len(dev)]
    h = h[: len(dev)]
    fire = np.load(OUT / "fireclock-local.npz")["counts"][: len(dev)]
    damage = np.load(DEST / "contact_local.npy", mmap_mode="r")[: len(dev), -3:].any(1)
    live = h[:, -1, :, 5] > 0
    side = np.arange(10) // 5
    valid = (
        live[:, :, None]
        & live[:, None, :]
        & (side[:, None] != side)
        & ~wall[:, 0]
        & ~wall[:, 1]
        & ~damage
        & ~damage.swapaxes(1, 2)
    )
    fired = (fire[:, 2] > 0) & ~fire[:, :2].any(1)
    silent = ~fire.any(1)
    r, i = np.where((valid & fired[:, None]).any(2))
    match = valid[r, i]
    x = h[:, -2]
    eye = x[r, i, :3].copy()
    eye[:, 2] += 64 - 18 * x[r, i, 11]
    body = x[r, :, :3].copy()
    body[:, :, 2] += 45 - 14 * x[r, :, 11]
    diff = body - eye[:, None]
    dist = np.linalg.norm(diff, axis=2).clip(min=1)
    unit = diff / dist[..., None]
    err = np.stack([angle(forward(h[:, k])[r, i, None], unit) for k in (-4, -3, -2, -1)], -1)
    gap = abs(err[:, :, None, 2] - err[:, None, :, 2])
    ratio = abs(np.log(dist[:, :, None] / dist[:, None, :]))
    eligible = (match & fired[r])[:, :, None] & (match & silent[r])[:, None, :]
    rows = []
    for limit, rad in ((15, 1.5), (5, 1.25)):
        ok = eligible & (gap <= limit) & (ratio <= np.log(rad))
        cost = np.where(ok, gap / limit + ratio / np.log(rad), np.inf)
        g = np.flatnonzero(ok.any((1, 2)))
        a, b = np.divmod(cost[g].reshape(len(g), 100).argmin(1), 10)
        assert ok[g, a, b].all()
        gains = -np.diff(err, axis=2)
        delta = gains[g, a] - gains[g, b]
        for name, value in zip(
            ("before", "during", "after", "after_minus_before"), [*delta.T, delta[:, 2] - delta[:, 0]], strict=True
        ):
            means = pd.Series(value).groupby(dev.series.to_numpy()[r[g]]).mean()
            rows.append(
                dict(
                    max_gap=limit,
                    ratio=rad,
                    period=name,
                    observers=len(g),
                    windows=len(np.unique(r[g])),
                    mean=value.mean(),
                    median=np.median(value),
                    positive=(means > 0).sum(),
                    series=len(means),
                )
            )
    t = pd.DataFrame(rows)
    print(t.to_string(index=False))
    t.to_csv(OUT / "shottrend.csv", index=False)


if __name__ == "__main__":
    main()
